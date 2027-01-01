# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""D=256 fixed-region attention across the admitted (query heads, KV heads) pairs.

16Q/2KV is the Qwen3.5-35B-A3B geometry; 24Q/4KV (GQA=6) is the Qwen3.5/3.6/3.8-27B one. The
pair only selects the physical schedule: 128-row query tiles cannot hold whole groups of
six, so GQA=6 runs the producer unpacked, and decode launches one CTA per KV head.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
    pytest.skip("Qwen3.5 FA4 head-geometry tests require SM100/B200", allow_module_level=True)

from invariant_kernel import ops  # noqa: E402
from invariant_kernel.kernels.qwen35.attention_config import (  # noqa: E402
    QWEN35_ATTENTION_HEAD_GEOMETRIES,
    qwen35_attention_head_geometry,
)
from invariant_kernel.kernels.qwen35.attention_ops import qwen35_lse_heads_first  # noqa: E402
from invariant_kernel.kernels.qwen35.fa4 import padded_pack  # noqa: E402
from invariant_kernel.kernels.qwen35.fa4 import runtime as fa4_runtime  # noqa: E402
from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import Sm100Decode  # noqa: E402
from invariant_kernel.kernels.qwen35.fa4.runtime import (  # noqa: E402
    Attention,
    Config,
    _producer_pack_gqa,
    run_varlen_paged_virtual,
)

DEVICE = torch.device("cuda")
BF16 = torch.bfloat16
GEOMETRIES = pytest.mark.parametrize("heads", QWEN35_ATTENTION_HEAD_GEOMETRIES, ids=lambda h: f"{h[0]}Q{h[1]}KV")


def _randn(*shape: int, seed: int, scale: float = 0.5) -> torch.Tensor:
    # A CPU generator keeps the draw identical on every GPU model.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=generator) * scale).to(device=DEVICE, dtype=BF16)


def _inputs(tokens: int, heads: tuple[int, int], seed: int):
    hq, hkv = heads
    return (
        _randn(tokens, hq, 256, seed=seed),
        _randn(tokens, hkv, 256, seed=seed + 1),
        _randn(tokens, hkv, 256, seed=seed + 2),
        _randn(tokens, hq, 256, seed=seed + 3),
    )


def _cu(*lengths: int) -> torch.Tensor:
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    return torch.tensor(bounds, dtype=torch.int32, device=DEVICE)


def _varlen(q, k, v, gate, *lengths: int):
    return ops.gated_fixed_region_attention_varlen(
        q.contiguous(), k.contiguous(), v.contiguous(), gate.contiguous(), _cu(*lengths),
        return_lse=True,
    )


def _reference(q, k, v, gate):
    """FP64 causal GQA attention of one sequence: gated output ``[T, Hq, 256]`` and LSE ``[T, Hq]``."""
    tokens, per_kv = q.shape[0], q.shape[1] // k.shape[1]
    kd = k.double().repeat_interleave(per_kv, dim=1)
    vd = v.double().repeat_interleave(per_kv, dim=1)
    scores = torch.einsum("thd,shd->hts", q.double(), kd) / 16.0
    future = torch.triu(torch.ones(tokens, tokens, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    out = torch.einsum("hts,shd->thd", torch.softmax(scores, dim=-1), vd)
    return out * torch.sigmoid(gate.double()), torch.logsumexp(scores, dim=-1).T


def _reference_grads(leaves, grad_out, lengths):
    """FP64 autograd of the reference attention over ragged ``lengths``."""
    leaves = [t.detach().double().requires_grad_(True) for t in leaves]
    loss, start = 0.0, 0
    for length in lengths:
        rows = slice(start, start + length)
        out, _ = _reference(*(t[rows] for t in leaves))
        loss = loss + (out * grad_out[rows].double()).sum()
        start += length
    return torch.autograd.grad(loss, leaves)


def _assert_grads_match_reference(grads, ref_grads):
    for name, grad, ref in zip(("dq", "dk", "dv", "dgate"), grads, ref_grads, strict=True):
        assert grad.shape == ref.shape and bool(torch.isfinite(grad.float()).all()), name
        cosine = torch.nn.functional.cosine_similarity(grad.double().flatten(), ref.flatten(), dim=0)
        assert cosine.item() > 0.9999, f"{name} cosine {cosine.item():.7f}"


def _paged_requests(ks, vs, page_size: int, seed: int):
    """Scatter each request's ``[L, Hkv, 256]`` K/V into shuffled pages of one strided (vLLM NHD-like) cache."""
    hkv = ks[0].shape[1]
    pages = [(k.shape[0] + page_size - 1) // page_size for k in ks]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(sum(pages) + 5, generator=generator, dtype=torch.int32).tolist()
    storage = torch.zeros((sum(pages) + 5, hkv, page_size, 512), dtype=BF16, device=DEVICE)
    k_cache, v_cache = storage.transpose(1, 2).split(256, dim=-1)
    # Slots past a request's last page name an allocated page that is never read.
    page_table = torch.full((len(ks), max(pages)), order[-1], dtype=torch.int32)
    for request, (k, v) in enumerate(zip(ks, vs, strict=True)):
        for page in range(pages[request]):
            physical = order.pop(0)
            page_table[request, page] = physical
            start, end = page * page_size, min(k.shape[0], (page + 1) * page_size)
            k_cache[physical, : end - start] = k[start:end]
            v_cache[physical, : end - start] = v[start:end]
    return k_cache, v_cache, page_table.to(DEVICE)


def _paged(k, v, page_size: int, seed: int):
    return _paged_requests([k], [v], page_size, seed)


def test_head_geometry_contract_names_the_supported_pairs():
    assert QWEN35_ATTENTION_HEAD_GEOMETRIES == ((16, 2), (24, 4))
    assert qwen35_attention_head_geometry(24, 4) == (24, 4, 6)
    for pair in ((12, 2), (24, 2), (16, 4), (32, 4)):
        with pytest.raises(ValueError, match="Unsupported D=256 attention heads"):
            qwen35_attention_head_geometry(*pair)


def test_pack_gqa_only_when_the_query_tile_holds_whole_groups():
    config = Config()
    assert _producer_pack_gqa(config, True, 8) is True
    assert _producer_pack_gqa(config, False, 8) is config.pack_gqa
    # 128 % 6 != 0: the packed 2-CTA producer cannot load Q by TMA, so GQA=6 stays unpacked.
    assert _producer_pack_gqa(config, True, 6) is False
    assert _producer_pack_gqa(Config(pack_gqa=True), False, 6) is False


@pytest.mark.gpu
@pytest.mark.sm100
@GEOMETRIES
def test_varlen_forward_matches_fp64_reference(heads):
    lengths = (700, 1, 513)
    q, k, v, gate = _inputs(sum(lengths), heads, seed=11)
    out, lse = _varlen(q, k, v, gate, *lengths)
    assert out.shape == q.shape and lse.shape == (sum(lengths), heads[0])
    start = 0
    for length in lengths:
        rows = slice(start, start + length)
        ref_out, ref_lse = _reference(q[rows], k[rows], v[rows], gate[rows])
        # BF16 operands and a BF16 result: the bound is a few BF16 ULPs of O(1) values.
        assert (out[rows].double() - ref_out).abs().max().item() < 0.02
        assert (lse[rows].double() - ref_lse).abs().max().item() < 1e-4
        start += length


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@GEOMETRIES
def test_varlen_rows_do_not_depend_on_packing_or_on_later_tokens(heads):
    length = 2052
    q, k, v, gate = _inputs(length, heads, seed=23)
    out, lse = _varlen(q, k, v, gate, length)
    for prefix in (1, 63, 64, 300, 512, 513, 1024):
        out_p, lse_p = _varlen(q[:prefix], k[:prefix], v[:prefix], gate[:prefix], prefix)
        assert torch.equal(out_p, out[:prefix]) and torch.equal(lse_p, lse[:prefix])
    # The same sequence packed behind two others.
    other = _inputs(385, heads, seed=29)
    packed = [torch.cat([a, a[:1], b]) for a, b in zip(other, (q, k, v, gate), strict=True)]
    out_b, lse_b = _varlen(*packed, 385, 1, length)
    assert torch.equal(out_b[386:], out) and torch.equal(lse_b[386:], lse)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@GEOMETRIES
@pytest.mark.parametrize(("length", "page_size"), [(1300, 64), (4500, 128)])
def test_training_forward_paged_prefill_and_decode_are_zero_ulp(heads, length, page_size):
    q, k, v, gate = _inputs(length, heads, seed=37 + length)
    out_f, lse_f = _varlen(q, k, v, gate, length)
    k_cache, v_cache, page_table = _paged(k, v, page_size, seed=41)
    used = torch.tensor([length], dtype=torch.int32, device=DEVICE)

    out_p, lse_p = ops.gated_fixed_region_attention_paged_prefill(
        q, k_cache, v_cache, gate, _cu(length), used, page_table, return_lse=True
    )
    assert torch.equal(out_p, out_f) and torch.equal(lse_p, lse_f)
    # Chunked prefill: the second chunk attends to the cached first one.
    cut = 777
    out_c, lse_c = ops.gated_fixed_region_attention_paged_prefill(
        q[cut:].contiguous(), k_cache, v_cache, gate[cut:].contiguous(), _cu(length - cut),
        used, page_table, return_lse=True,
    )
    assert torch.equal(out_c, out_f[cut:]) and torch.equal(lse_c, lse_f[cut:])

    # One decode step per position; every request shares the page table and differs in used K.
    positions = [0, 5, 63, 64, 127, 128, 511, 512, 513, 1023, 1024, 1299]
    if length > 4096:
        positions += [2047, 2048, 4095, 4096, length - 1]
    capacity = page_table.shape[1] * page_size
    for batch in (1, len(positions), 64):
        picked = [positions[-1]] if batch == 1 else (positions * 8)[:batch]
        index = torch.tensor(picked, device=DEVICE)
        out_d, lse_d = ops.gated_fixed_region_attention_paged_decode(
            q[index].contiguous(), k_cache, v_cache, gate[index].contiguous(),
            page_table.expand(batch, -1).contiguous(), (index + 1).to(torch.int32),
            max_kv_len=capacity, return_lse=True,
        )
        assert torch.equal(out_d, out_f[index]), f"decode output drifted at batch={batch}"
        assert torch.equal(lse_d, lse_f[index]), f"decode LSE drifted at batch={batch}"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@GEOMETRIES
@pytest.mark.parametrize(("region_size", "page_size"), [(512, 64), (512, 128), (256, 64)])
def test_ragged_requests_agree_across_prefill_chunks_and_decode_widths(heads, region_size, page_size):
    lengths = (1300, 1, 777, 2049)
    q, k, v, gate = _inputs(sum(lengths), heads, seed=101)
    out_f, lse_f = ops.gated_fixed_region_attention_varlen(
        q, k, v, gate, _cu(*lengths), region_size=region_size, return_lse=True
    )
    bounds = _cu(*lengths).tolist()
    spans = list(zip(bounds, bounds[1:], strict=False))
    k_cache, v_cache, page_table = _paged_requests(
        [k[a:b] for a, b in spans], [v[a:b] for a, b in spans], page_size, seed=103
    )
    used = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
    capacity = page_table.shape[1] * page_size

    out_p, lse_p = ops.gated_fixed_region_attention_paged_prefill(
        q, k_cache, v_cache, gate, _cu(*lengths), used, page_table,
        region_size=region_size, return_lse=True,
    )
    assert torch.equal(out_p, out_f) and torch.equal(lse_p, lse_f)
    # Each request prefills only its tail against its own cached prefix.
    tails = (300, 1, 5, 1025)
    rows = torch.cat([torch.arange(b - n, b) for (_, b), n in zip(spans, tails, strict=True)]).to(DEVICE)
    out_c, lse_c = ops.gated_fixed_region_attention_paged_prefill(
        q[rows].contiguous(), k_cache, v_cache, gate[rows].contiguous(), _cu(*tails), used, page_table,
        region_size=region_size, return_lse=True,
    )
    assert torch.equal(out_c, out_f[rows]) and torch.equal(lse_c, lse_f[rows])

    # One decode step for every request, each with its own page table and used length.
    last = torch.tensor([b - 1 for _, b in spans], device=DEVICE)
    out_d, lse_d = ops.gated_fixed_region_attention_paged_decode(
        q[last].contiguous(), k_cache, v_cache, gate[last].contiguous(), page_table, used,
        max_kv_len=capacity, region_size=region_size, return_lse=True,
    )
    assert torch.equal(out_d, out_f[last]) and torch.equal(lse_d, lse_f[last])
    # Three query tokens per request take the virtual-split route of the decode op.
    requests = [0, 2, 3]
    window = torch.stack([torch.arange(spans[r][1] - 3, spans[r][1]) for r in requests]).to(DEVICE)
    out_w, lse_w = ops.gated_fixed_region_attention_paged_decode(
        q[window].contiguous(), k_cache, v_cache, gate[window].contiguous(),
        page_table[requests].contiguous(), used[requests].contiguous(),
        max_kv_len=capacity, region_size=region_size, return_lse=True,
    )
    assert out_w.shape == (3, 3, heads[0], 256) and lse_w.shape == (3, 3, heads[0])
    assert torch.equal(out_w, out_f[window]) and torch.equal(lse_w, lse_f[window])


def _count_padded_launches(monkeypatch) -> list[int]:
    calls = []
    original = fa4_runtime.run_padded_pack
    monkeypatch.setattr(
        fa4_runtime, "run_padded_pack",
        lambda *args, **kwargs: (calls.append(1), original(*args, **kwargs))[1],
    )
    return calls


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("tails", [(3, 16, 64, 1), (64, 64, 64, 64), (65, 64, 64, 64), (200, 1, 3, 500)])
def test_gqa6_short_query_prefill_keeps_bits_on_either_schedule(monkeypatch, tails):
    """Short GQA=6 queries run as padded packed launches; the route never changes a bit."""
    heads, lengths = (24, 4), (1500, 700, 2049, 900)
    q, k, v, gate = _inputs(sum(lengths), heads, seed=113)
    out_f, lse_f = _varlen(q, k, v, gate, *lengths)
    bounds = _cu(*lengths).tolist()
    spans = list(zip(bounds, bounds[1:], strict=False))
    k_cache, v_cache, page_table = _paged_requests(
        [k[a:b] for a, b in spans], [v[a:b] for a, b in spans], 64, seed=127
    )
    used = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
    rows = torch.cat([torch.arange(b - n, b) for (_, b), n in zip(spans, tails, strict=True)]).to(DEVICE)
    q_t, gate_t = q[rows].contiguous(), gate[rows].contiguous()

    def run():
        out, ungated = torch.empty_like(q_t), torch.empty_like(q_t)
        lse = torch.empty((q_t.shape[0], heads[0]), dtype=torch.float32, device=DEVICE)
        run_varlen_paged_virtual(
            q_t, k_cache, v_cache, _cu(*tails), used, page_table,
            output=out, lse=lse, gate=gate_t, ungated=ungated,
        )
        return out, lse, ungated

    short = sum(tails) <= padded_pack.MAX_MEAN_QUERY * len(tails)
    assert short == (tails in ((3, 16, 64, 1), (64, 64, 64, 64)))
    # Four requests fit the device in one or two unpacked waves; count one tile per wave
    # so that the default route of the short cases is the padded one.
    monkeypatch.setattr(fa4_runtime, "_sm_count", lambda device: 2)
    padded_by_default = short
    calls = _count_padded_launches(monkeypatch)
    default = run()
    assert bool(calls) == padded_by_default
    assert torch.equal(default[0], out_f[rows]) and torch.equal(default[1], lse_f[rows])
    monkeypatch.setattr(padded_pack, "MAX_MEAN_QUERY", 0)
    unpacked = run()
    monkeypatch.setattr(padded_pack, "MAX_MEAN_QUERY", 1 << 30)
    padded = run()
    assert len(calls) == (2 if padded_by_default else 1)
    for a, b, c in zip(default, unpacked, padded, strict=True):
        assert torch.equal(a, b) and torch.equal(a, c)
    # The ungated attention primal is the gated output before its sigmoid product.
    assert not torch.equal(default[2], default[0])


def _short_query_batch(lengths, tail: int, seed: int, capacity: int):
    """24Q/4KV paged-prefill operands for the last ``tail`` tokens of each request, and the forward's rows."""
    q, k, v, gate = _inputs(sum(lengths), (24, 4), seed=seed)
    out_f, lse_f = _varlen(q, k, v, gate, *lengths)
    bounds = _cu(*lengths).tolist()
    spans = list(zip(bounds, bounds[1:], strict=False))
    k_cache, v_cache, page_table = _paged_requests(
        [k[a:b] for a, b in spans], [v[a:b] for a, b in spans], 64, seed=seed + 5
    )
    # Unused slots name an allocated page; they widen the KV capacity the route is chosen on.
    spare = page_table[:, -1:].expand(-1, capacity // 64 - page_table.shape[1])
    page_table = torch.cat([page_table, spare], dim=1).contiguous()
    rows = torch.cat([torch.arange(b - tail, b) for _, b in spans]).to(DEVICE)
    operands = (
        q[rows].contiguous(), k_cache, v_cache, gate[rows].contiguous(), _cu(*[tail] * len(lengths)),
        torch.tensor(lengths, dtype=torch.int32, device=DEVICE), page_table,
    )
    return operands, out_f[rows], lse_f[rows]


_EIGHT_LENGTHS = (300, 700, 513, 1025, 400, 640, 900, 333)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize(
    ("tail", "capacity", "padded"),
    [(1, 4096, True), (64, 4096, True), (65, 4096, False), (65, 16384, True), (128, 16384, True), (129, 16384, False)],
)
def test_public_paged_prefill_selects_the_padded_route_on_the_real_device(monkeypatch, tail, capacity, padded):
    """Eight requests pass two unpacked waves on 148/152 SMs, so nothing about the device is faked."""
    calls = _count_padded_launches(monkeypatch)
    operands, out_f, lse_f = _short_query_batch(_EIGHT_LENGTHS, tail, seed=131, capacity=capacity)
    out, lse = ops.gated_fixed_region_attention_paged_prefill(*operands, return_lse=True)
    assert bool(calls) == padded
    assert torch.equal(out, out_f) and torch.equal(lse, lse_f)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize(("tail", "padded"), [(16, True), (200, False)])
def test_gqa6_paged_prefill_replays_changed_inputs_in_a_cuda_graph(monkeypatch, tail, padded):
    calls = _count_padded_launches(monkeypatch)
    bound, out_f, lse_f = _short_query_batch(_EIGHT_LENGTHS, tail, seed=137, capacity=4096)
    ops.gated_fixed_region_attention_paged_prefill(*bound, return_lse=True)
    calls.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = ops.gated_fixed_region_attention_paged_prefill(*bound, return_lse=True)
    assert bool(calls) == padded
    graph.replay()
    assert torch.equal(out, out_f) and torch.equal(lse, lse_f)
    # Same shapes, every operand rewritten in place, the request lengths and pages included.
    changed, out_c, lse_c = _short_query_batch(_EIGHT_LENGTHS[::-1], tail, seed=139, capacity=4096)
    for target, source in zip(bound, changed, strict=True):
        target.copy_(source)
    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    graph.replay()
    assert torch.equal(out, out_c) and torch.equal(lse, lse_c)
    assert not torch.equal(out_c, out_f)


def test_padded_pack_route_needs_short_queries_and_more_than_two_unpacked_waves():
    def padded(batch, total_q, *, kv_capacity=8192, heads=(24, 4), sm_count=152):
        return padded_pack.prefers_padded_pack(
            batch=batch, total_q=total_q, kv_capacity=kv_capacity,
            query_heads=heads[0], kv_heads=heads[1], sm_count=sm_count,
        )

    # 152 SMs hold 76 2-CTA tiles and a short request has 24: 6 requests are two waves, 7 are three.
    assert [padded(batch, 16 * batch) for batch in (1, 3, 4, 6, 7, 32)] == [False] * 4 + [True] * 2
    assert padded(32, 64 * 32) and not padded(32, 64 * 32 + 1)
    # From a 16K KV capacity on, a scan costs more than the second launch through 128 tokens.
    assert not padded(32, 65 * 32, kv_capacity=16384 - 64)
    assert padded(32, 128 * 32, kv_capacity=16384) and not padded(32, 128 * 32 + 1, kv_capacity=16384)
    # A device with fewer SMs reaches three waves earlier.
    assert [padded(batch, 16 * batch, sm_count=96) for batch in (4, 5)] == [False, True]
    # KV heads that do not pair up, or groups past eight, do not fit the packed launch.
    assert not padded(64, 64, heads=(18, 3)) and not padded(64, 64, heads=(24, 2))
    # Groups of eight are packed as they are: there is nothing to pad.
    assert not padded(64, 64, heads=(16, 2)) and not padded(64, 64, heads=(32, 4))


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize(
    ("heads", "region_size", "padded"), [((24, 4), 512, True), ((24, 4), 64, False), ((16, 2), 512, False)]
)
def test_padded_route_runs_only_where_padding_makes_the_producer_pack(monkeypatch, heads, region_size, padded):
    """R64 takes the 1-CTA producer, unpacked by default: padding would add a launch for nothing."""
    calls = _count_padded_launches(monkeypatch)
    batch, tail, tokens, config = 32, 4, 300, Config(region_size=region_size)
    q, k, v, gate = _inputs(tokens, heads, seed=149)
    k_cache, v_cache, page_table = _paged(k, v, 64, seed=151)
    used = torch.full((batch,), tokens, dtype=torch.int32, device=DEVICE)

    def run(q, gate, lengths, used, page_table):
        out, lse = torch.empty_like(q), torch.empty(q.shape[:2], dtype=torch.float32, device=DEVICE)
        return run_varlen_paged_virtual(
            q, k_cache, v_cache, _cu(*lengths), used, page_table, output=out, lse=lse, gate=gate, config=config,
        )

    full, full_lse = run(q, gate, [tokens], used[:1], page_table)
    assert not calls
    out, lse = run(
        q[-tail:].repeat(batch, 1, 1), gate[-tail:].repeat(batch, 1, 1), [tail] * batch, used,
        page_table.repeat(batch, 1),
    )
    assert bool(calls) == padded
    assert torch.equal(out, full[-tail:].repeat(batch, 1, 1))
    assert torch.equal(lse, full_lse[-tail:].repeat(batch, 1))


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("separate_ungated", [False, True])
def test_padded_route_leaves_rows_past_seqused_q_untouched(monkeypatch, separate_ungated):
    """The producer skips those rows, so the padded copies must not write scratch memory over them."""
    calls = _count_padded_launches(monkeypatch)
    tail, batch = 16, len(_EIGHT_LENGTHS)
    operands, _, _ = _short_query_batch(_EIGHT_LENGTHS, tail, seed=163, capacity=4096)
    q, k_cache, v_cache, gate, cu, used_k, page_table = operands
    counts = [0, 16, 5, 0, 1, 16, 9, 0]
    used_q = torch.tensor(counts, dtype=torch.int32, device=DEVICE)
    skipped = (torch.arange(batch * tail, device=DEVICE) % tail) >= used_q.repeat_interleave(tail)

    def run():
        out, lse = torch.full_like(q, 3.0), torch.full(q.shape[:2], 9.0, device=DEVICE)
        ungated = torch.full_like(q, 5.0) if separate_ungated else None
        run_varlen_paged_virtual(
            q, k_cache, v_cache, cu, used_k, page_table, output=out, lse=lse,
            gate=gate if separate_ungated else None, ungated=ungated, seqused_q=used_q,
        )
        return out, lse, ungated if separate_ungated else out

    padded = run()
    assert calls
    calls.clear()
    monkeypatch.setattr(padded_pack, "MAX_MEAN_QUERY", 0)
    unpacked = run()
    assert not calls
    assert all(torch.equal(a, b) for a, b in zip(padded, unpacked, strict=True))
    _, lse, target = padded
    assert bool((lse[skipped] == 9.0).all())
    assert bool((target[skipped] == (5.0 if separate_ungated else 3.0)).all())
    assert not bool((lse[~skipped] == 9.0).any())


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_decode_plan_rejects_another_head_pair():
    """The kernel is compiled for one pair; the other one used to launch and return wrong rows."""
    with pytest.raises(TypeError, match="query_heads"):
        Sm100Decode(1, 512, 512, 64, True, False, True, DEVICE)
    for planned, bound in ((16, 2), (24, 4)), ((24, 4), (16, 2)):
        plan = Sm100Decode(
            1, 512, 512, 64, True, False, True, DEVICE, query_heads=planned[0], kv_heads=planned[1]
        )
        q, k, v, gate = _inputs(1, bound, seed=157)
        k_cache, v_cache, page_table = _paged(k, v, 64, seed=163)
        used = torch.ones(1, dtype=torch.int32, device=DEVICE)
        lse = torch.empty((1, 1, bound[0]), dtype=torch.float32, device=DEVICE)
        with pytest.raises(ValueError, match=f"planned for {planned[0]}Q/{planned[1]}KV, got {bound[0]}Q"):
            plan.bind(q[None], k_cache, v_cache, gate[None], torch.empty_like(q[None]), lse, page_table, None, used)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_backward_kernels_are_not_shared_between_head_geometries():
    """Alternate the pairs at one token count: every gradient is right, and every repeat keeps its bits."""
    lengths = (520, 1, 300)
    first = {}
    for _ in range(2):
        for heads in QWEN35_ATTENTION_HEAD_GEOMETRIES:
            leaves = [t.requires_grad_(True) for t in _inputs(sum(lengths), heads, seed=107)]
            grad_out = _randn(sum(lengths), heads[0], 256, seed=109, scale=1.0)
            out = ops.gated_fixed_region_attention_varlen(*leaves, _cu(*lengths))
            grads = torch.autograd.grad(out, leaves, grad_out)
            if heads in first:
                assert all(torch.equal(x, y) for x, y in zip(grads, first[heads], strict=True))
            else:
                # Repeats alone would agree even if one pair replayed the other's kernel.
                _assert_grads_match_reference(grads, _reference_grads(leaves, grad_out, lengths))
            first[heads] = grads


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_gqa6_rows_equal_the_same_heads_launched_as_gqa8():
    """A query head keeps its bits whichever head pair it is launched in."""
    length = 1100
    q, k, v, gate = _inputs(length, (24, 4), seed=53)
    out, lse = _varlen(q, k, v, gate, length)
    filler_q, filler_g = _randn(length, 2, 256, seed=59), _randn(length, 2, 256, seed=61)
    for pair in (0, 2):
        # KV heads (pair, pair + 1), each with its six query heads plus two unrelated ones.
        q8 = torch.cat([q[:, 6 * pair : 6 * pair + 6], filler_q, q[:, 6 * pair + 6 : 6 * pair + 12], filler_q], dim=1)
        g8 = torch.cat([gate[:, 6 * pair : 6 * pair + 6], filler_g, gate[:, 6 * pair + 6 : 6 * pair + 12], filler_g], dim=1)
        out8, lse8 = _varlen(q8, k[:, pair : pair + 2], v[:, pair : pair + 2], g8, length)
        for j in range(2):
            mine = slice(6 * (pair + j), 6 * (pair + j) + 6)
            theirs = slice(8 * j, 8 * j + 6)
            assert torch.equal(out[:, mine], out8[:, theirs])
            assert torch.equal(lse[:, mine], lse8[:, theirs])


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_compiled_kernels_are_not_shared_between_head_geometries():
    """Same token count, alternating pairs: a cache keyed without the heads would cross them."""
    length = 600
    expected = {}
    for _ in range(2):
        for heads in QWEN35_ATTENTION_HEAD_GEOMETRIES:
            q, k, v, gate = _inputs(length, heads, seed=67)
            out, lse = _varlen(q, k, v, gate, length)
            k_cache, v_cache, page_table = _paged(k, v, 64, seed=71)
            out_p = ops.gated_fixed_region_attention_paged_prefill(
                q, k_cache, v_cache, gate, _cu(length),
                torch.tensor([length], dtype=torch.int32, device=DEVICE), page_table,
            )
            ref_out, _ = _reference(q, k, v, gate)
            assert (out.double() - ref_out).abs().max().item() < 0.02
            assert torch.equal(out_p, out)
            if heads in expected:
                assert torch.equal(out, expected[heads][0]) and torch.equal(lse, expected[heads][1])
            expected[heads] = (out, lse)


@pytest.mark.gpu
@pytest.mark.sm100
@GEOMETRIES
def test_backward_matches_fp64_autograd(heads):
    lengths = (520, 1, 300)
    leaves = [t.requires_grad_(True) for t in _inputs(sum(lengths), heads, seed=79)]
    grad_out = _randn(sum(lengths), heads[0], 256, seed=83, scale=1.0)
    out = ops.gated_fixed_region_attention_varlen(*leaves, _cu(*lengths))
    grads = torch.autograd.grad(out, leaves, grad_out)
    _assert_grads_match_reference(grads, _reference_grads(leaves, grad_out, lengths))


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("heads", [1, 16, 24, 33])
def test_lse_heads_first_transposes_any_head_count(heads):
    tokens = 1000
    storage = torch.randn(tokens, heads + 3, device=DEVICE)
    for lse in (storage[:, :heads], storage[:, :heads].contiguous()):
        result = qwen35_lse_heads_first(lse)
        assert result.is_contiguous() and torch.equal(result, lse.mT)


@pytest.mark.gpu
@pytest.mark.sm100
def test_unsupported_head_pairs_and_decode_plans_fail_closed():
    q, k, v, gate = _inputs(64, (16, 2), seed=89)
    with pytest.raises(ValueError, match="Unsupported D=256 attention heads"):
        ops.gated_fixed_region_attention_varlen(q[:, :12].contiguous(), k, v, gate[:, :12].contiguous(), _cu(64))
    with pytest.raises(ValueError, match="Unsupported D=256 attention heads"):
        ops.gated_fixed_region_attention_varlen(q, k[:, :1].contiguous(), v[:, :1].contiguous(), gate, _cu(64))
    # The warp-MMA reference decode (taken here for want of pages) and the debug
    # intermediates are 16Q/2KV layouts.
    q6, k6, v6, gate6 = (t.unsqueeze(0) for t in _inputs(64, (24, 4), seed=97))
    with pytest.raises(ValueError, match="16Q/2KV only"):
        Attention(q6[:, :1], k6, v6, gate=gate6[:, :1], route="decode")
    with pytest.raises(ValueError, match="16Q/2KV split decode layouts"):
        Attention(q6, k6, v6, gate=gate6, route="virtual", debug=True)
