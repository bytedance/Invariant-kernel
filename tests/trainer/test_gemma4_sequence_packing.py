# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma 4 SM100 sequence-packing (`use_remove_padding=True`) contracts and GPU verification.

Verifies:
1. Legacy ``validate_gemma4_triton_sequence_packing_compatibility(..., "triton_gqa", True)``
   continues failing closed with ``RuntimeError("... excludes sequence packing ...")``.
2. ``compute_gemma4_invariant_sequence_layout`` + ``rows_from_layout`` + VeRL FSDP2
   ``_patch_verl_fsdp_build_module`` + ``_patch_verl_gemma4_chunked_output`` handle
   ``use_remove_padding in (False, True)`` strictly.
3. On SM100/B200 GPU:
   - Global FA4 (``D=512, R=512`` + ``gemma4_d512_backward_sm100``): ``F_packed == F_padded == P``
     (``0-ULP`` vs scrambled ``page_size=64`` paged rollout and permuted order) + zero cross-sequence
     backward bleed + Gate-2 backward parity.
   - Sliding-Window FA4 (``D=256, R=128, window=1024`` + ``gemma4_swa_fa4`` +
     ``gemma4_swa_backward_cute``): ``F_packed == F_padded == P`` (``0-ULP`` vs scrambled
     ``page_size=16`` paged rollout and permuted order) + zero cross-sequence backward bleed +
     Gate-2 backward parity.
   - Full Gemma 4 decoder (``sliding_attention`` + ``full_attention`` +
     ``prepare_gemma4_model_for_training(..., enable_training_optimizations=True)`` +
     ``install_gemma4_cute_swa_backward`` + ``install_chunked_output`` + ``fully_shard`` FSDP2 +
     gradient checkpointing, ``total=2112 >= 2048``): ``0-ULP`` forward on ``last_hidden_state``,
     ``log_probs``, and ``entropy``, zero padding-token gradient leak, and Gate-2 backward parity.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest
import torch

_verl_or_full = (
    pytest.mark.full if importlib.util.find_spec("verl") is None else (lambda fn: fn)
)


def _is_sm100_gemma4_ready() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        return False
    try:
        import transformers.models.gemma4.modeling_gemma4  # noqa: F401
        return True
    except ImportError:
        return False


_sm100_gemma4_only = pytest.mark.skipif(
    not _is_sm100_gemma4_ready(),
    reason="SM100 (B200) GPU and Gemma 4 transformers support required",
)


from _shared.numerics import diff_bits as _diff_bits
from _shared.numerics import cos_sim as _cos_sim
from _shared.numerics import rel_l2 as _rel_l2
from _shared.refs import segment_slices as _segment_slices

@pytest.fixture(autouse=True)
def isolate_gemma4_process_routes(monkeypatch):
    try:
        from transformers.models.gemma4 import modeling_gemma4
    except ImportError:
        yield
        return

    from invariant_kernel.integrations.transformers.gemma4 import (
        cute_swa_backward,
        direct_rope,
        fused_swa,
        invariant_rope,
    )

    monkeypatch.setattr(direct_rope, "_DIRECT_ROPE_SELECTED", False)
    original_apply = invariant_rope._ORIGINAL_APPLY_ROTARY or modeling_gemma4.apply_rotary_pos_emb
    monkeypatch.setattr(invariant_rope, "_ORIGINAL_APPLY_ROTARY", original_apply)
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", original_apply)
    monkeypatch.setattr(
        fused_swa.invariant_attention,
        "_load_shared_attention_api",
        fused_swa._original_shared_attention_api,
    )
    monkeypatch.setattr(
        cute_swa_backward.invariant_attention._InvariantFrontierAttention,
        "forward",
        staticmethod(cute_swa_backward._original_forward),
    )
    monkeypatch.setattr(
        cute_swa_backward.invariant_attention._InvariantFrontierAttention,
        "backward",
        staticmethod(cute_swa_backward._original_backward),
    )
    yield


# ============================================================================
# 1. CPU Contract Tests
# ============================================================================


def test_gemma4_legacy_triton_sequence_packing_guard_still_fails_closed():
    from invariant_kernel.integrations.transformers.gemma4.attention import (
        validate_gemma4_triton_sequence_packing_compatibility,
    )

    with pytest.raises(RuntimeError, match="excludes sequence packing"):
        validate_gemma4_triton_sequence_packing_compatibility(None, "triton_gqa", True)

    validate_gemma4_triton_sequence_packing_compatibility(None, "triton_gqa", False)
    validate_gemma4_triton_sequence_packing_compatibility(None, "sdpa", True)


def test_gemma4_invariant_sequence_layout_and_row_metadata_packing():
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        compute_gemma4_invariant_sequence_layout,
    )
    from invariant_kernel.integrations.transformers.gemma4.row_metadata import rows_from_layout

    # Unpadded packed [1, T]: layout splits segments, rows_from_layout returns None (all rows valid).
    pos_packed = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 0, 1]], dtype=torch.long)
    layout_packed = compute_gemma4_invariant_sequence_layout(pos_packed, None)
    assert layout_packed == (((0, 3), (3, 8), (8, 10)),)
    assert rows_from_layout(layout_packed, None) is None

    # Right-padded packed [1, T + pad]: layout splits valid prefix, rows_from_layout gathers valid prefix.
    pos_padded = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 0, 0, 0]], dtype=torch.long)
    mask_padded = torch.tensor([[1] * 10 + [0] * 3], dtype=torch.long)
    layout_padded = compute_gemma4_invariant_sequence_layout(pos_padded, mask_padded)
    assert layout_padded == (((0, 3), (3, 8), (8, 10)),)
    row_map = rows_from_layout(layout_padded, mask_padded)
    assert row_map is not None
    assert row_map.indices.tolist() == list(range(10))

    # Single unpadded sequence returns None (no segmentation needed).
    assert compute_gemma4_invariant_sequence_layout(torch.arange(6).unsqueeze(0), None) is None

    # Malformed jumps or batch > 1 position resets fail closed.
    for bad_pos in (
        torch.tensor([[1, 2, 3]], dtype=torch.long),
        torch.tensor([[0, 1, 3]], dtype=torch.long),
        torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3]], dtype=torch.long),
    ):
        with pytest.raises(RuntimeError):
            compute_gemma4_invariant_sequence_layout(bad_pos, None)


@_verl_or_full
def test_gemma4_verl_fsdp_and_chunked_output_accept_remove_padding(monkeypatch):
    from verl.workers.engine.fsdp import transformer_impl
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as Engine

    from invariant_kernel.integrations.verl.gemma4.patches import fsdp
    from invariant_kernel.integrations.verl.gemma4.patches.output import (
        _patch_verl_gemma4_chunked_output,
    )

    # 1. FSDPEngine._build_module admits explicit bool use_remove_padding in (False, True).
    monkeypatch.setattr(
        transformer_impl.FSDPEngine, "_build_module", lambda self: SimpleNamespace(built=True)
    )
    monkeypatch.setattr(fsdp, "_configure_zero_safe_gemma4_module", lambda *a, **kw: None)
    monkeypatch.setattr(fsdp, "apply_gemma4_attention_backend", lambda *a, **kw: None)
    monkeypatch.setattr(fsdp, "_audit_gemma4_invariant_training_route", lambda *a, **kw: None)
    fsdp._patch_verl_fsdp_build_module()

    def _make_engine(**overrides):
        base = dict(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="gemma4"),
                local_path="/tmp/fake",
                use_liger=False,
                use_fused_kernels=False,
            ),
            engine_config=SimpleNamespace(),
            use_remove_padding=True,
            ulysses_sequence_parallel_size=1,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    for mode in (False, True):
        built = transformer_impl.FSDPEngine._build_module(_make_engine(use_remove_padding=mode))
        assert built.built is True

    for bad_mode in (None, 1, 0, "true"):
        with pytest.raises(RuntimeError, match="use_remove_padding"):
            transformer_impl.FSDPEngine._build_module(_make_engine(use_remove_padding=bad_mode))

    with pytest.raises(RuntimeError, match="sequence parallelism"):
        transformer_impl.FSDPEngine._build_module(_make_engine(ulysses_sequence_parallel_size=2))

    # 2. Chunked output prepares packed [1, T_packed] inputs and reconstructs jagged NestedTensors.
    monkeypatch.setattr(Engine, "prepare_model_inputs", Engine.prepare_model_inputs)
    monkeypatch.setattr(Engine, "prepare_model_outputs", Engine.prepare_model_outputs)
    _patch_verl_gemma4_chunked_output()

    class Micro(dict):
        batch_size = (3,)

    engine = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="gemma4")),
        use_ulysses_sp=False,
        pad_to_length=None,
        _get_packed_pad_size=lambda _n: 0,
        _gather_and_unpad_packed=lambda tensor, _pad: tensor,
    )
    ids = torch.nested.nested_tensor(
        [torch.tensor([11, 12]), torch.tensor([21, 22, 23]), torch.tensor([31])],
        layout=torch.jagged,
    )
    positions = torch.nested.nested_tensor(
        [torch.arange(2), torch.arange(3), torch.arange(1)],
        layout=torch.jagged,
    )
    micro = Micro(
        input_ids=ids,
        position_ids=positions,
        temperature=torch.tensor([0.7, 1.2, 0.9]),
        use_remove_padding=True,
        calculate_entropy=True,
    )
    inputs, output_args = Engine.prepare_model_inputs(engine, micro)
    assert inputs["input_ids"].tolist() == [[11, 12, 21, 22, 23, 31]]
    assert inputs["position_ids"].tolist() == [[0, 1, 0, 1, 2, 0]]
    assert inputs["attention_mask"] is None
    req = inputs["_gemma4_scoring"]
    assert req.indices.tolist() == [0, 1, 2, 3, 4, 5]
    # Upstream VeRL rolls input_ids_rmpad by -1 across the packed [1, T_packed] axis.
    assert req.labels.tolist() == [12, 21, 22, 23, 31, 11]
    assert req.temperatures.dtype == torch.int32
    assert torch.allclose(
        req.temperatures.view(torch.float32),
        torch.tensor([0.7, 0.7, 1.2, 1.2, 1.2, 0.9]),
    )

    scores = {"log_probs": torch.arange(6, dtype=torch.float32), "entropy": torch.ones(6)}
    actual = Engine.prepare_model_outputs(engine, {"gemma4_scores": scores}, output_args, micro, None)
    assert actual["log_probs"].offsets().tolist() == [0, 2, 5, 6]
    assert torch.equal(actual["log_probs"].values(), scores["log_probs"])
    assert actual["entropy"].offsets().tolist() == [0, 2, 5, 6]
    assert torch.equal(actual["entropy"].values(), scores["entropy"])


# ============================================================================
# 2. SM100 (B200) GPU Verification Tests
# ============================================================================


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_gemma4_only
@pytest.mark.parametrize(
    "lengths",
    [
        [256, 640, 384],  # Crosses R=512; all >=256 & %128==0 -> hits gemma4_d512_backward_sm100!
        [145, 640, 273],  # Ragged mix: 640 hits gemma4_d512_backward_sm100, 145/273 hit Triton bwd!
    ],
)
def test_gemma4_global_fa4_packed_vs_padded_vs_rollout_and_bwd_sm100(lengths):
    """Verify Global FA4 (D=512, R=512) F_packed == F_padded == P (0-ULP) + SM100 backward."""
    from invariant_kernel.kernels.gemma4.attention_config import GEMMA4_FULL_ATTENTION_REGION_SIZE
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        compute_gemma4_invariant_sequence_layout,
        gemma4_invariant_frontier_attention,
    )
    from invariant_kernel.kernels.gemma4.attention.fa4.runtime import Attention, Config

    device = torch.device("cuda")
    torch.manual_seed(4401 + sum(lengths))
    batch = len(lengths)
    total = sum(lengths)
    max_len = max(lengths)
    seg_slices = _segment_slices(lengths)
    mod = SimpleNamespace(is_causal=True)

    q_seqs = [torch.randn(1, 16, L, 512, device=device, dtype=torch.bfloat16) * 0.2 for L in lengths]
    k_seqs = [torch.randn(1, 2, L, 512, device=device, dtype=torch.bfloat16) * 0.2 for L in lengths]
    v_seqs = [torch.randn(1, 2, L, 512, device=device, dtype=torch.bfloat16) * 0.2 for L in lengths]

    q_packed = torch.cat(q_seqs, dim=2)
    k_packed = torch.cat(k_seqs, dim=2)
    v_packed = torch.cat(v_seqs, dim=2)
    pos_packed = torch.cat([torch.arange(L, device=device) for L in lengths]).unsqueeze(0)
    layout_packed = compute_gemma4_invariant_sequence_layout(pos_packed, None)

    q_dense = torch.zeros((batch, 16, max_len, 512), device=device, dtype=torch.bfloat16)
    k_dense = torch.zeros((batch, 2, max_len, 512), device=device, dtype=torch.bfloat16)
    v_dense = torch.zeros((batch, 2, max_len, 512), device=device, dtype=torch.bfloat16)
    mask_dense = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    pos_dense = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    for r, L in enumerate(lengths):
        q_dense[r : r + 1, :, :L] = q_seqs[r]
        k_dense[r : r + 1, :, :L] = k_seqs[r]
        v_dense[r : r + 1, :, :L] = v_seqs[r]
        mask_dense[r, :L] = 1
        pos_dense[r, :L] = torch.arange(L, device=device)
    layout_dense = compute_gemma4_invariant_sequence_layout(pos_dense, mask_dense)

    with torch.inference_mode():
        out_packed, _ = gemma4_invariant_frontier_attention(
            mod,
            q_packed,
            k_packed,
            v_packed,
            None,
            scaling=1.0,
            sliding_window=0,
            _gemma4_invariant_sequence_layout=layout_packed,
        )
        out_padded, _ = gemma4_invariant_frontier_attention(
            mod,
            q_dense,
            k_dense,
            v_dense,
            None,
            scaling=1.0,
            sliding_window=0,
            _gemma4_invariant_sequence_layout=layout_dense,
        )
        for r, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
            assert _diff_bits(out_packed[0, sl], out_padded[r, :L]) == 0

        # Permuted subsequence order [1, 2, 0]: 0-ULP identical!
        perm = [1, 2, 0]
        perm_lengths = [lengths[i] for i in perm]
        perm_slices = _segment_slices(perm_lengths)
        pos_perm = torch.cat([torch.arange(L, device=device) for L in perm_lengths]).unsqueeze(0)
        layout_perm = compute_gemma4_invariant_sequence_layout(pos_perm, None)
        out_perm, _ = gemma4_invariant_frontier_attention(
            mod,
            torch.cat([q_seqs[i] for i in perm], dim=2),
            torch.cat([k_seqs[i] for i in perm], dim=2),
            torch.cat([v_seqs[i] for i in perm], dim=2),
            None,
            scaling=1.0,
            sliding_window=0,
            _gemma4_invariant_sequence_layout=layout_perm,
        )
        for p_idx, orig_idx in enumerate(perm):
            assert _diff_bits(out_perm[0, perm_slices[p_idx]], out_packed[0, seg_slices[orig_idx]]) == 0

        # Paged rollout P (page_size=64, scrambled physical KV pages + garbage tail tokens): 0-ULP!
        page_size = 64
        pages_per_req = [(L + page_size - 1) // page_size for L in lengths]
        max_pages = max(pages_per_req)
        total_pages = sum(pages_per_req) + 6
        perm_pages = torch.randperm(total_pages, device=device, dtype=torch.int32)
        k_cache = torch.randn(total_pages, page_size, 2, 512, device=device, dtype=torch.bfloat16)
        v_cache = torch.randn(total_pages, page_size, 2, 512, device=device, dtype=torch.bfloat16)
        page_table = torch.zeros((batch, max_pages), device=device, dtype=torch.int32)
        cursor = 0
        for r, (L, n_pg) in enumerate(zip(lengths, pages_per_req, strict=True)):
            req_pages = perm_pages[cursor : cursor + n_pg]
            cursor += n_pg
            page_table[r, :n_pg] = req_pages
            k_bnhd = k_seqs[r].squeeze(0).transpose(0, 1)  # [L, 2, 512]
            v_bnhd = v_seqs[r].squeeze(0).transpose(0, 1)
            for pos in range(L):
                pg = int(req_pages[pos // page_size].item())
                off = pos % page_size
                k_cache[pg, off].copy_(k_bnhd[pos])
                v_cache[pg, off].copy_(v_bnhd[pos])

        q_rollout = q_dense.transpose(1, 2).contiguous()  # [B, max_len, 16, 512]
        seqused = torch.tensor(lengths, device=device, dtype=torch.int32)
        plan = Attention(
            q_rollout,
            k_cache,
            v_cache,
            config=Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE),
            page_table=page_table,
            seqused_q=seqused,
            seqused_k=seqused,
            route="virtual",
        )
        out_rollout_p, _ = plan.run()
        for r, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
            assert _diff_bits(out_packed[0, sl], out_rollout_p[r, :L]) == 0

    # Backward cross-sequence isolation: loss on subsequence 1 leaves 0.0 grad on 0 & 2.
    qp_iso = q_packed.detach().clone().requires_grad_(True)
    kp_iso = k_packed.detach().clone().requires_grad_(True)
    vp_iso = v_packed.detach().clone().requires_grad_(True)
    out_iso, _ = gemma4_invariant_frontier_attention(
        mod,
        qp_iso,
        kp_iso,
        vp_iso,
        None,
        scaling=1.0,
        sliding_window=0,
        _gemma4_invariant_sequence_layout=layout_packed,
    )
    out_iso[0, seg_slices[1]].float().sum().backward()
    for g in (qp_iso.grad, kp_iso.grad, vp_iso.grad):
        assert g is not None
        assert float(g[0, :, seg_slices[0]].abs().max().item()) == 0.0
        assert float(g[0, :, seg_slices[2]].abs().max().item()) == 0.0
        assert float(g[0, :, seg_slices[1]].abs().max().item()) > 0.0

    # Gate-2 backward parity: packed vs padded.
    do_valid = torch.randn(1, total, 16, 512, device=device, dtype=torch.bfloat16) * 0.1
    do_dense = torch.zeros((batch, max_len, 16, 512), device=device, dtype=torch.bfloat16)
    for r, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
        do_dense[r, :L] = do_valid[0, sl]

    qp = q_packed.detach().clone().requires_grad_(True)
    kp = k_packed.detach().clone().requires_grad_(True)
    vp = v_packed.detach().clone().requires_grad_(True)
    yp, _ = gemma4_invariant_frontier_attention(
        mod, qp, kp, vp, None, scaling=1.0, sliding_window=0, _gemma4_invariant_sequence_layout=layout_packed
    )
    (yp.float() * do_valid.float()).sum().backward()

    qd = q_dense.detach().clone().requires_grad_(True)
    kd = k_dense.detach().clone().requires_grad_(True)
    vd = v_dense.detach().clone().requires_grad_(True)
    yd, _ = gemma4_invariant_frontier_attention(
        mod, qd, kd, vd, None, scaling=1.0, sliding_window=0, _gemma4_invariant_sequence_layout=layout_dense
    )
    (yd.float() * do_dense.float()).sum().backward()

    for r, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
        for gp_t, gd_t in ((qp.grad, qd.grad), (kp.grad, kd.grad), (vp.grad, vd.grad)):
            assert _cos_sim(gp_t[0, :, sl], gd_t[r, :, :L]) > 0.9999
            assert _rel_l2(gp_t[0, :, sl], gd_t[r, :, :L]) < 5e-3
            if L < max_len:
                assert float(gd_t[r, :, L:].abs().max().item()) == 0.0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_gemma4_only
def test_gemma4_swa_fa4_packed_vs_padded_vs_rollout_and_cute_backward():
    """Verify SWA (D=256, R=128, window=1024) F_packed == F_padded == P (0-ULP) + CuTe backward."""
    from invariant_kernel.integrations.transformers.gemma4.cute_swa_backward import (
        install_gemma4_cute_swa_backward,
    )
    from invariant_kernel.integrations.transformers.gemma4.fused_swa import install_gemma4_fused_swa
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        compute_gemma4_invariant_sequence_layout,
        gemma4_invariant_frontier_attention,
    )
    from invariant_kernel.kernels.gemma4.swa.paged_fused import gemma4_swa_paged_fused_forward

    install_gemma4_fused_swa()
    install_gemma4_cute_swa_backward()

    device = torch.device("cuda")
    torch.manual_seed(4402)
    # 145 crosses R=128; 1152 crosses window=1024 AND triggers gemma4_swa_backward_cute (>=1024)!
    lengths = [145, 1152, 272]
    batch = len(lengths)
    total = sum(lengths)
    max_len = max(lengths)
    seg_slices = _segment_slices(lengths)
    mod = SimpleNamespace(is_causal=True)

    q_seqs = [torch.randn(1, 16, L, 256, device=device, dtype=torch.bfloat16) * 0.2 for L in lengths]
    k_seqs = [torch.randn(1, 8, L, 256, device=device, dtype=torch.bfloat16) * 0.2 for L in lengths]
    v_seqs = [torch.randn(1, 8, L, 256, device=device, dtype=torch.bfloat16) * 0.2 for L in lengths]

    q_packed = torch.cat(q_seqs, dim=2)
    k_packed = torch.cat(k_seqs, dim=2)
    v_packed = torch.cat(v_seqs, dim=2)
    pos_packed = torch.cat([torch.arange(L, device=device) for L in lengths]).unsqueeze(0)
    layout_packed = compute_gemma4_invariant_sequence_layout(pos_packed, None)

    q_dense = torch.zeros((batch, 16, max_len, 256), device=device, dtype=torch.bfloat16)
    k_dense = torch.zeros((batch, 8, max_len, 256), device=device, dtype=torch.bfloat16)
    v_dense = torch.zeros((batch, 8, max_len, 256), device=device, dtype=torch.bfloat16)
    mask_dense = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    pos_dense = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    for r, L in enumerate(lengths):
        q_dense[r : r + 1, :, :L] = q_seqs[r]
        k_dense[r : r + 1, :, :L] = k_seqs[r]
        v_dense[r : r + 1, :, :L] = v_seqs[r]
        mask_dense[r, :L] = 1
        pos_dense[r, :L] = torch.arange(L, device=device)
    layout_dense = compute_gemma4_invariant_sequence_layout(pos_dense, mask_dense)

    with torch.inference_mode():
        out_packed, _ = gemma4_invariant_frontier_attention(
            mod,
            q_packed,
            k_packed,
            v_packed,
            None,
            scaling=1.0,
            sliding_window=1024,
            _gemma4_invariant_sequence_layout=layout_packed,
        )
        out_padded, _ = gemma4_invariant_frontier_attention(
            mod,
            q_dense,
            k_dense,
            v_dense,
            None,
            scaling=1.0,
            sliding_window=1024,
            _gemma4_invariant_sequence_layout=layout_dense,
        )
        for r, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
            assert _diff_bits(out_packed[0, sl], out_padded[r, :L]) == 0

        # Permuted subsequence order [2, 0, 1]: 0-ULP identical!
        perm = [2, 0, 1]
        perm_lengths = [lengths[i] for i in perm]
        perm_slices = _segment_slices(perm_lengths)
        pos_perm = torch.cat([torch.arange(L, device=device) for L in perm_lengths]).unsqueeze(0)
        layout_perm = compute_gemma4_invariant_sequence_layout(pos_perm, None)
        out_perm, _ = gemma4_invariant_frontier_attention(
            mod,
            torch.cat([q_seqs[i] for i in perm], dim=2),
            torch.cat([k_seqs[i] for i in perm], dim=2),
            torch.cat([v_seqs[i] for i in perm], dim=2),
            None,
            scaling=1.0,
            sliding_window=1024,
            _gemma4_invariant_sequence_layout=layout_perm,
        )
        for p_idx, orig_idx in enumerate(perm):
            assert _diff_bits(out_perm[0, perm_slices[p_idx]], out_packed[0, seg_slices[orig_idx]]) == 0

        # Paged rollout P (page_size=16, scrambled physical KV pages + garbage tail tokens): 0-ULP!
        page_size = 16
        pages_per_req = [(L + page_size - 1) // page_size for L in lengths]
        max_pages = max(pages_per_req)
        total_pages = sum(pages_per_req) + 12
        perm_pages = torch.randperm(total_pages, device=device, dtype=torch.int32)
        k_cache = torch.randn(total_pages, page_size, 8, 256, device=device, dtype=torch.bfloat16)
        v_cache = torch.randn(total_pages, page_size, 8, 256, device=device, dtype=torch.bfloat16)
        block_table = torch.zeros((batch, max_pages), device=device, dtype=torch.int32)
        cursor = 0
        for r, (L, n_pg) in enumerate(zip(lengths, pages_per_req, strict=True)):
            req_pages = perm_pages[cursor : cursor + n_pg]
            cursor += n_pg
            block_table[r, :n_pg] = req_pages
            k_bnhd = k_seqs[r].squeeze(0).transpose(0, 1)  # [L, 8, 256]
            v_bnhd = v_seqs[r].squeeze(0).transpose(0, 1)
            for pos in range(L):
                pg = int(req_pages[pos // page_size].item())
                off = pos % page_size
                k_cache[pg, off].copy_(k_bnhd[pos])
                v_cache[pg, off].copy_(v_bnhd[pos])

        q_varlen = q_packed.squeeze(0).transpose(0, 1).contiguous()  # [total, 16, 256]
        q_start_loc = torch.tensor([0, 145, 145 + 1152, total], device=device, dtype=torch.int32)
        seq_lens = torch.tensor(lengths, device=device, dtype=torch.int32)
        out_rollout_p, _, _ = gemma4_swa_paged_fused_forward(
            q_varlen,
            k_cache,
            v_cache,
            query_start_loc=q_start_loc,
            seq_lens=seq_lens,
            block_table=block_table,
            max_query_len=max_len,
            max_seq_len=max_len,
            scale=1.0,
        )
        assert _diff_bits(out_packed.squeeze(0), out_rollout_p) == 0

    # Backward cross-sequence isolation: loss on subsequence 1 leaves 0.0 grad on 0 & 2.
    qp_iso = q_packed.detach().clone().requires_grad_(True)
    kp_iso = k_packed.detach().clone().requires_grad_(True)
    vp_iso = v_packed.detach().clone().requires_grad_(True)
    out_iso, _ = gemma4_invariant_frontier_attention(
        mod,
        qp_iso,
        kp_iso,
        vp_iso,
        None,
        scaling=1.0,
        sliding_window=1024,
        _gemma4_invariant_sequence_layout=layout_packed,
    )
    out_iso[0, seg_slices[1]].float().sum().backward()
    for g in (qp_iso.grad, kp_iso.grad, vp_iso.grad):
        assert g is not None
        assert float(g[0, :, seg_slices[0]].abs().max().item()) == 0.0
        assert float(g[0, :, seg_slices[2]].abs().max().item()) == 0.0
        assert float(g[0, :, seg_slices[1]].abs().max().item()) > 0.0

    # Gate-2 backward parity: packed vs padded (including CuTe SWA backward on segment 1).
    do_valid = torch.randn(1, total, 16, 256, device=device, dtype=torch.bfloat16) * 0.1
    do_dense = torch.zeros((batch, max_len, 16, 256), device=device, dtype=torch.bfloat16)
    for r, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
        do_dense[r, :L] = do_valid[0, sl]

    qp = q_packed.detach().clone().requires_grad_(True)
    kp = k_packed.detach().clone().requires_grad_(True)
    vp = v_packed.detach().clone().requires_grad_(True)
    yp, _ = gemma4_invariant_frontier_attention(
        mod, qp, kp, vp, None, scaling=1.0, sliding_window=1024, _gemma4_invariant_sequence_layout=layout_packed
    )
    (yp.float() * do_valid.float()).sum().backward()

    qd = q_dense.detach().clone().requires_grad_(True)
    kd = k_dense.detach().clone().requires_grad_(True)
    vd = v_dense.detach().clone().requires_grad_(True)
    yd, _ = gemma4_invariant_frontier_attention(
        mod, qd, kd, vd, None, scaling=1.0, sliding_window=1024, _gemma4_invariant_sequence_layout=layout_dense
    )
    (yd.float() * do_dense.float()).sum().backward()

    for r, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
        for gp_t, gd_t in ((qp.grad, qd.grad), (kp.grad, kd.grad), (vp.grad, vd.grad)):
            assert _cos_sim(gp_t[0, :, sl], gd_t[r, :, :L]) > 0.9999
            assert _rel_l2(gp_t[0, :, sl], gd_t[r, :, :L]) < 5e-3
            if L < max_len:
                assert float(gd_t[r, :, L:].abs().max().item()) == 0.0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_gemma4_only
def test_gemma4_full_decoder_fsdp2_and_training_optimizations_packing():
    """Verify full Gemma 4 stack (SWA + Global FA4 + native MoE + direct RoPE + head + FSDP2)."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import DTensor
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )

    from invariant_kernel.integrations.transformers.gemma4.attention import (
        apply_gemma4_attention_backend,
        prepare_gemma4_attention_backend,
    )
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
        ScoringRequest,
        install_chunked_output,
    )
    from invariant_kernel.integrations.transformers.gemma4.cute_swa_backward import (
        install_gemma4_cute_swa_backward,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        compute_gemma4_invariant_sequence_layout,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_rope import (
        _restore_text_rotary_fp32_buffers,
    )
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        Gemma4ForConditionalGenerationWithSparseSFTLoss,
        prepare_gemma4_model_for_training,
    )
    from invariant_kernel.integrations.verl.gemma4.patches.fsdp import (
        _freeze_gemma4_vision_tower,
    )
    from invariant_kernel.integrations.transformers.gemma4.row_metadata import rows_from_layout
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    device = torch.device("cuda")
    torch.manual_seed(4403)
    prepare_gemma4_attention_backend("triton_gqa")

    text_cfg = Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=2816,
        intermediate_size=2112,
        num_hidden_layers=30,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
        sliding_window=1024,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        attention_k_eq_v=True,
        attention_bias=False,
        use_double_wide_mlp=False,
        hidden_activation="gelu_pytorch_tanh",
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
        layer_types=["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(30)],
    )
    vision_cfg = Gemma4VisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=72,
    )
    cfg = Gemma4Config(text_config=text_cfg, vision_config=vision_cfg)

    with torch.device("meta"):
        model = Gemma4ForConditionalGenerationWithSparseSFTLoss(cfg)
    model.model.vision_tower = torch.nn.Module()
    model.model.embed_vision = torch.nn.Module()
    apply_gemma4_attention_backend(model, "triton_gqa")
    prepare_gemma4_model_for_training(model, enable_training_optimizations=True)

    # Retain 1 sliding_attention layer (0) + 1 full_attention layer (5) for fast 2-layer GPU verification.
    lm = model.model.language_model
    lm.layers = torch.nn.ModuleList([lm.layers[0], lm.layers[5]])
    for idx, layer in enumerate(lm.layers):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = idx
    for target_cfg in (model.config.text_config, lm.config):
        target_cfg.num_hidden_layers = 2
        target_cfg.layer_types = ["sliding_attention", "full_attention"]

    model.to_empty(device=device)
    model.to(dtype=torch.bfloat16)
    model.tie_weights()
    model.set_dummy_vision(enabled=False)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not torch.is_floating_point(p):
                continue
            if p.ndim == 0 or name.endswith(".layer_scalar"):
                p.fill_(1.0)
            elif "norm" in name:
                p.uniform_(0.8, 1.2)
            else:
                p.normal_(0.0, 0.02)
    _restore_text_rotary_fp32_buffers(lm.rotary_emb)
    _freeze_gemma4_vision_tower(model, fp32_storage=False)
    install_gemma4_cute_swa_backward(model)
    install_chunked_output(model)

    # Total = 192 + 1152 + 768 = 2112 >= 2048 -> hits native_schedule_moe, SWA>=1024 CuTe bwd, and FA4 D512 bwd!
    lengths = [192, 1152, 768]
    total = sum(lengths)
    max_len = max(lengths)
    batch = len(lengths)

    seq_ids = [torch.randint(10, 50000, (L,), device=device) for L in lengths]
    seq_pos = [torch.arange(L, device=device, dtype=torch.long) for L in lengths]
    seq_temps = [0.7, 1.0, 1.25]

    packed_ids = torch.cat(seq_ids).unsqueeze(0)
    packed_pos = torch.cat(seq_pos).unsqueeze(0)
    packed_labels = torch.randint(10, 50000, (total,), device=device)
    packed_temps = torch.cat(
        [torch.full((L,), t, device=device, dtype=torch.float32) for L, t in zip(lengths, seq_temps, strict=True)]
    )

    dense_ids = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    dense_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    dense_pos = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for r, (L, ids_s, pos_s) in enumerate(zip(lengths, seq_ids, seq_pos, strict=True)):
        dense_ids[r, :L] = ids_s
        dense_mask[r, :L] = 1
        dense_pos[r, :L] = pos_s

    dense_layout = compute_gemma4_invariant_sequence_layout(dense_pos, dense_mask)
    dense_rows = rows_from_layout(dense_layout, dense_mask)
    assert dense_rows is not None

    req_packed = ScoringRequest(
        indices=torch.arange(total, device=device, dtype=torch.long),
        labels=packed_labels,
        temperatures=fp32_bits(packed_temps),
        calculate_entropy=True,
        chunk_size=512,
    )
    req_padded = ScoringRequest(
        indices=dense_rows.indices,
        labels=packed_labels,
        temperatures=fp32_bits(packed_temps),
        calculate_entropy=True,
        chunk_size=512,
    )

    with torch.inference_mode():
        hid_packed = model.model(
            input_ids=packed_ids, attention_mask=None, position_ids=packed_pos, use_cache=False
        ).last_hidden_state.squeeze(0)
        hid_padded = model.model(
            input_ids=dense_ids, attention_mask=dense_mask, position_ids=dense_pos, use_cache=False
        ).last_hidden_state
        assert _diff_bits(hid_packed, dense_rows.gather(hid_padded)) == 0
        del hid_packed, hid_padded

        scores_packed = {
            k: v.detach().clone()
            for k, v in model(
                input_ids=packed_ids,
                attention_mask=None,
                position_ids=packed_pos,
                use_cache=False,
                _gemma4_scoring=req_packed,
            )["gemma4_scores"].items()
        }
        scores_padded = {
            k: v.detach().clone()
            for k, v in model(
                input_ids=dense_ids,
                attention_mask=dense_mask,
                position_ids=dense_pos,
                use_cache=False,
                _gemma4_scoring=req_padded,
            )["gemma4_scores"].items()
        }
        assert _diff_bits(scores_packed["log_probs"], scores_padded["log_probs"]) == 0
        assert _diff_bits(scores_packed["entropy"], scores_padded["entropy"]) == 0

    # Upcast trainable weights to FP32 master weights, enable gradient checkpointing, and wrap with FSDP2.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad and torch.is_floating_point(p):
                p.data = p.data.to(torch.float32)
    _restore_text_rotary_fp32_buffers(lm.rotary_emb)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (1,))
        child_mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            output_dtype=torch.bfloat16,
            cast_forward_inputs=False,
        )
        root_mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            output_dtype=None,
            cast_forward_inputs=False,
        )
        ignored_vision = {p for p in model.parameters() if not p.requires_grad}
        for layer in lm.layers:
            fully_shard(layer, mesh=mesh, mp_policy=child_mp, reshard_after_forward=True)
        fully_shard(
            model,
            mesh=mesh,
            mp_policy=root_mp,
            reshard_after_forward=True,
            ignored_params=ignored_vision,
        )

        loss_weights = torch.randn(total, device=device, dtype=torch.float32)

        model.zero_grad(set_to_none=True)
        fsdp_scores_packed = model(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=packed_pos,
            use_cache=False,
            _gemma4_scoring=req_packed,
        )["gemma4_scores"]
        assert _diff_bits(fsdp_scores_packed["log_probs"].detach(), scores_packed["log_probs"]) == 0
        assert _diff_bits(fsdp_scores_packed["entropy"].detach(), scores_packed["entropy"]) == 0
        (fsdp_scores_packed["log_probs"] * loss_weights - 0.01 * fsdp_scores_packed["entropy"]).sum().backward()
        grads_packed = {
            n: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().cpu()
            for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }

        model.zero_grad(set_to_none=True)
        fsdp_scores_padded = model(
            input_ids=dense_ids,
            attention_mask=dense_mask,
            position_ids=dense_pos,
            use_cache=False,
            _gemma4_scoring=req_padded,
        )["gemma4_scores"]
        assert _diff_bits(fsdp_scores_padded["log_probs"].detach(), scores_padded["log_probs"]) == 0
        assert _diff_bits(fsdp_scores_padded["entropy"].detach(), scores_padded["entropy"]) == 0
        (fsdp_scores_padded["log_probs"] * loss_weights - 0.01 * fsdp_scores_padded["entropy"]).sum().backward()

        trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert len(grads_packed) == len(trainable_params)

        # Verify zero padding-token gradient leak into tied embed_tokens.weight[0] (seq_ids in [10, 50000)).
        emb_grad = lm.embed_tokens.weight.grad
        emb_grad_full = emb_grad.full_tensor() if isinstance(emb_grad, DTensor) else emb_grad
        assert float(grads_packed["model.language_model.embed_tokens.weight"][0].abs().max().item()) == 0.0
        assert float(emb_grad_full[0].abs().max().item()) == 0.0

        for name, p in trainable_params:
            assert p.grad is not None, name
            gp = grads_packed[name]
            gd = (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().cpu()
            assert torch.isfinite(gp).all() and torch.isfinite(gd).all(), name
            assert _cos_sim(gp, gd) > 0.999, f"{name}: cos={_cos_sim(gp, gd)}"
            tol = 1e-2 if "embed_tokens" in name else 5e-3
            assert _rel_l2(gp, gd) < tol, f"{name}: rel_l2={_rel_l2(gp, gd)}"
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()
