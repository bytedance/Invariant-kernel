# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for SM100 selected-logprob stride invariance, MoE E_ACTUAL masking, and logprob label ctx."""

from __future__ import annotations

import contextlib
import inspect

import pytest
import torch

from invariant_kernel.integrations.transformers import _invariant_logprob_base as lp_base
from invariant_kernel.kernels.common.logprob import sm100_selected as sel
from invariant_kernel.kernels.common.moe import sm100_swiglu, triton_sort


@pytest.mark.kernel
@pytest.mark.contract
def test_sm100_selected_unaligned_stride_wrappers_suppress_stride_specialization() -> None:
    """All 4 unaligned-stride wrappers reuse the base kernel fn and disable ``logits_stride`` specialization."""
    pairs = (
        (
            sel._sm100_tile_exp_sum_unaligned_stride_kernel,
            sel._sm100_tile_exp_sum_kernel,
            {"num_rows", "logits_stride"},
        ),
        (
            sel._sm100_selected_logprob_unaligned_stride_kernel,
            sel._sm100_selected_logprob_kernel,
            {"logits_stride"},
        ),
        (
            sel._sm100_tempered_tile_exp_sum_unaligned_stride_kernel,
            sel._sm100_tempered_tile_exp_sum_kernel,
            {"num_rows", "logits_stride"},
        ),
        (
            sel._sm100_tempered_selected_logprob_unaligned_stride_kernel,
            sel._sm100_tempered_selected_logprob_kernel,
            {"logits_stride"},
        ),
    )
    for unaligned, aligned, required_dns in pairs:
        assert unaligned is not aligned
        assert unaligned.fn is aligned.fn
        dns = set(getattr(unaligned, "do_not_specialize", ()) or ())
        assert required_dns.issubset(dns), (
            f"{unaligned} missing do_not_specialize={required_dns}, got {dns}"
        )


@pytest.mark.kernel
@pytest.mark.contract
def test_sm100_selected_dispatch_routes_non16_vocab_to_unaligned_wrappers_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU dispatch spy verifying ``vocab_size % 16 != 0`` routes to unaligned-stride wrappers (aligned untouched)."""
    calls: list[str] = []

    class _SpyKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, _grid):
            def _launcher(*_args, **_kwargs) -> None:
                calls.append(self.tag)

            return _launcher

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    for attr in (
        "_sm100_tile_max_kernel",
        "_sm100_fold_max_kernel",
        "_sm100_tile_exp_sum_kernel",
        "_sm100_tile_exp_sum_unaligned_stride_kernel",
        "_sm100_fold_selected_logprob_vec_kernel",
        "_sm100_fold_selected_logprob_kernel",
        "_sm100_selected_logprob_kernel",
        "_sm100_selected_logprob_unaligned_stride_kernel",
        "_sm100_tempered_tile_max_kernel",
        "_sm100_tempered_tile_exp_sum_kernel",
        "_sm100_tempered_tile_exp_sum_unaligned_stride_kernel",
        "_sm100_tempered_fold_selected_logprob_vec_kernel",
        "_sm100_tempered_selected_logprob_kernel",
        "_sm100_tempered_selected_logprob_unaligned_stride_kernel",
    ):
        monkeypatch.setattr(sel, attr, _SpyKernel(attr))

    # Add synthetic aligned & unaligned split-tile configs to exercise both split and 1-CTA paths.
    test_split_cfgs = dict(sel._SPLIT_TILE_CONFIGS)
    test_split_cfgs[1024] = (2, 2, 1, 2, 2, 1, 2)
    test_split_cfgs[1002] = (2, 2, 1, 2, 2, 1, 2)
    monkeypatch.setattr(sel, "_SPLIT_TILE_CONFIGS", test_split_cfgs)

    token_ids = torch.zeros((4,), dtype=torch.int64)
    temps = torch.ones((4,), dtype=torch.float32)
    out = torch.empty((4,), dtype=torch.float32)

    # 1. Aligned vocab (1024 % 16 == 0): split + non-split use original aligned kernels.
    logits_aligned = torch.zeros((4, 1024), dtype=torch.bfloat16)
    calls.clear()
    sel.launch_sm100_selected_logprobs(
        logits_aligned, token_ids, out, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
    )
    assert "_sm100_tile_exp_sum_kernel" in calls
    assert "_sm100_tile_exp_sum_unaligned_stride_kernel" not in calls

    calls.clear()
    sel.launch_sm100_selected_logprobs(
        logits_aligned,
        token_ids,
        out,
        num_token_ids=1,
        max_contiguous_4=True,
        scalar_topk=True,
        split_max_rows=1,
    )
    assert calls == ["_sm100_selected_logprob_kernel"]

    calls.clear()
    sel.launch_sm100_tempered_selected_logprobs(logits_aligned, token_ids, temps, out)
    assert "_sm100_tempered_tile_exp_sum_kernel" in calls
    assert "_sm100_tempered_tile_exp_sum_unaligned_stride_kernel" not in calls

    calls.clear()
    sel.launch_sm100_tempered_selected_logprobs(
        logits_aligned, token_ids, temps, out, split_max_rows=1
    )
    assert calls == ["_sm100_tempered_selected_logprob_kernel"]

    # 2. Unaligned vocab (1002 % 16 != 0), both contiguous and padded-stride view (stride=1008):
    #    both MUST route to the *_unaligned_stride_kernel wrappers!
    logits_unaligned_contig = torch.zeros((4, 1002), dtype=torch.bfloat16)
    logits_unaligned_padded_view = torch.zeros((4, 1008), dtype=torch.bfloat16)[:, :1002]
    assert logits_unaligned_contig.stride(0) == 1002
    assert logits_unaligned_padded_view.stride(0) == 1008

    for logits_view in (logits_unaligned_contig, logits_unaligned_padded_view):
        calls.clear()
        sel.launch_sm100_selected_logprobs(
            logits_view, token_ids, out, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
        )
        assert "_sm100_tile_exp_sum_unaligned_stride_kernel" in calls
        assert "_sm100_tile_exp_sum_kernel" not in calls

        calls.clear()
        sel.launch_sm100_selected_logprobs(
            logits_view,
            token_ids,
            out,
            num_token_ids=1,
            max_contiguous_4=True,
            scalar_topk=True,
            split_max_rows=1,
        )
        assert calls == ["_sm100_selected_logprob_unaligned_stride_kernel"]

        calls.clear()
        sel.launch_sm100_tempered_selected_logprobs(logits_view, token_ids, temps, out)
        assert "_sm100_tempered_tile_exp_sum_unaligned_stride_kernel" in calls
        assert "_sm100_tempered_tile_exp_sum_kernel" not in calls

        calls.clear()
        sel.launch_sm100_tempered_selected_logprobs(
            logits_view, token_ids, temps, out, split_max_rows=1
        )
        assert calls == ["_sm100_tempered_selected_logprob_unaligned_stride_kernel"]


@pytest.mark.kernel
@pytest.mark.contract
def test_triton_sort_e_actual_masking_and_logprob_label_alias_contracts() -> None:
    """Guard ``E_ACTUAL`` masking in ``gemma4_fwd_padded_starts_kernel`` and int64 label preservation."""
    sig = inspect.signature(triton_sort.gemma4_fwd_padded_starts_kernel.fn)
    assert "E_ACTUAL" in sig.parameters
    assert sig.parameters["E_ACTUAL"].default == 0
    sort_src = inspect.getsource(triton_sort.gemma4_fwd_padded_starts_kernel.fn)
    assert "mask = expert_offsets < E_ACTUAL" in sort_src
    assert "mask=mask, other=0" in sort_src

    routed_src = inspect.getsource(sm100_swiglu._triton_small_m_routed)
    assert "E_ACTUAL=geom.local_experts" in routed_src

    # Verify make_selected_logprobs_autograd passes int64 labels directly without creating a view alias.
    saved: list[torch.Tensor] = []
    orig_save = lp_base.save_selected_logprobs_ctx

    def _spy_save(ctx, logits, labels):
        saved.append(labels)
        return orig_save(ctx, logits, labels)

    fn_cls = lp_base.make_selected_logprobs_autograd(
        provider_loader=lambda: (lambda logits, labels: torch.zeros(labels.shape, dtype=torch.float32)),
        vocab_size=32,
    )
    logits = torch.randn((2, 3, 32), dtype=torch.float32, requires_grad=True)
    labels_i64 = torch.zeros((2, 3), dtype=torch.int64)
    labels_i32 = torch.zeros((2, 3), dtype=torch.int32)

    lp_base.save_selected_logprobs_ctx = _spy_save
    try:
        fn_cls.apply(logits, labels_i64)
        fn_cls.apply(logits, labels_i32)
    finally:
        lp_base.save_selected_logprobs_ctx = orig_save

    assert saved[0] is labels_i64
    assert saved[1].dtype is torch.int64 and saved[1].shape == labels_i32.shape


def _require_sm100() -> torch.device:
    from invariant_kernel.kernels.common.arch import is_sm100

    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    device = torch.device("cuda")
    if not is_sm100(device):
        pytest.skip("SM100 CUDA required")
    return device


@pytest.mark.gpu
@pytest.mark.kernel
def test_sm100_selected_logprobs_unaligned_vocab_and_outer_stride_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1-GPU SM100 verification of contiguous vs padded ``V % 16 != 0`` and unaligned outer-stride views."""
    device = _require_sm100()
    torch.manual_seed(2026)

    test_split_cfgs = dict(sel._SPLIT_TILE_CONFIGS)
    test_split_cfgs[2034] = (2, 2, 1, 2, 2, 1, 2)
    test_split_cfgs[2048] = (2, 2, 1, 2, 2, 1, 2)
    monkeypatch.setattr(sel, "_SPLIT_TILE_CONFIGS", test_split_cfgs)

    rows = 9
    temps = torch.linspace(0.7, 1.3, rows, dtype=torch.float32, device=device)

    # 1. Non-16-aligned vocab (V=2034, 2034 % 16 == 2): contiguous (stride=2034), 16-aligned padded
    #    (stride=2048), and odd-padded (stride=2039) views with poisoned NaN padding must match 0-ULP.
    v_odd = 2034
    base_odd = torch.randn((rows, v_odd), dtype=torch.bfloat16, device=device) * 2.0
    ids_odd = torch.randint(0, v_odd, (rows,), dtype=torch.int64, device=device)
    pad16_buf = torch.full((rows, 2048), float("nan"), dtype=torch.bfloat16, device=device)
    pad16_view = pad16_buf[:, :v_odd]
    pad16_view.copy_(base_odd)
    pad_unaligned_buf = torch.full((rows, 2039), float("nan"), dtype=torch.bfloat16, device=device)
    pad_unaligned_view = pad_unaligned_buf[:, :v_odd]
    pad_unaligned_view.copy_(base_odd)
    assert pad16_view.stride(0) == 2048 and pad_unaligned_view.stride(0) == 2039

    ref_odd_untemp = base_odd.float().log_softmax(dim=-1).gather(-1, ids_odd[:, None]).squeeze(-1)
    ref_odd_temp = (
        (base_odd.float() / temps[:, None])
        .log_softmax(dim=-1)
        .gather(-1, ids_odd[:, None])
        .squeeze(-1)
    )

    for split_max_rows in (4096, 1):
        for mc4 in (False, True):
            out_contig = torch.empty((rows,), dtype=torch.float32, device=device)
            out_pad16 = torch.empty((rows,), dtype=torch.float32, device=device)
            out_pad_unaligned = torch.empty((rows,), dtype=torch.float32, device=device)
            sel.launch_sm100_selected_logprobs(
                base_odd,
                ids_odd,
                out_contig,
                num_token_ids=1,
                max_contiguous_4=mc4,
                scalar_topk=True,
                split_max_rows=split_max_rows,
            )
            sel.launch_sm100_selected_logprobs(
                pad16_view,
                ids_odd,
                out_pad16,
                num_token_ids=1,
                max_contiguous_4=mc4,
                scalar_topk=True,
                split_max_rows=split_max_rows,
            )
            sel.launch_sm100_selected_logprobs(
                pad_unaligned_view,
                ids_odd,
                out_pad_unaligned,
                num_token_ids=1,
                max_contiguous_4=mc4,
                scalar_topk=True,
                split_max_rows=split_max_rows,
            )
            assert torch.isfinite(out_contig).all()
            assert torch.equal(out_pad16, out_contig)
            assert torch.equal(out_pad_unaligned, out_contig)
            torch.testing.assert_close(out_contig, ref_odd_untemp, atol=2e-6, rtol=1e-6)

        t_contig = torch.empty((rows,), dtype=torch.float32, device=device)
        t_pad16 = torch.empty((rows,), dtype=torch.float32, device=device)
        t_pad_unaligned = torch.empty((rows,), dtype=torch.float32, device=device)
        sel.launch_sm100_tempered_selected_logprobs(
            base_odd, ids_odd, temps, t_contig, split_max_rows=split_max_rows
        )
        sel.launch_sm100_tempered_selected_logprobs(
            pad16_view, ids_odd, temps, t_pad16, split_max_rows=split_max_rows
        )
        sel.launch_sm100_tempered_selected_logprobs(
            pad_unaligned_view, ids_odd, temps, t_pad_unaligned, split_max_rows=split_max_rows
        )
        assert torch.isfinite(t_contig).all()
        assert torch.equal(t_pad16, t_contig)
        assert torch.equal(t_pad_unaligned, t_contig)
        torch.testing.assert_close(t_contig, ref_odd_temp, atol=2e-6, rtol=1e-6)

    # 2. Aligned vocab (V=2048, V % 16 == 0) with 16-aligned padded stride (2064 -> 0-ULP vs contiguous)
    #    and unaligned outer strides (2053 vs 2055 -> poisoned padding ignored, 0-ULP between unaligned
    #    strides, and <= 2e-6 vs contiguous / pure-PyTorch reference).
    v_al = 2048
    base_al = torch.randn((rows, v_al), dtype=torch.bfloat16, device=device) * 2.0
    ids_al = torch.randint(0, v_al, (rows,), dtype=torch.int64, device=device)
    al_pad16_buf = torch.full((rows, 2064), float("nan"), dtype=torch.bfloat16, device=device)
    al_pad16 = al_pad16_buf[:, :v_al]
    al_pad16.copy_(base_al)
    al_u1_buf = torch.full((rows, 2053), float("nan"), dtype=torch.bfloat16, device=device)
    al_u1 = al_u1_buf[:, :v_al]
    al_u1.copy_(base_al)
    al_u2_buf = torch.full((rows, 2055), float("nan"), dtype=torch.bfloat16, device=device)
    al_u2 = al_u2_buf[:, :v_al]
    al_u2.copy_(base_al)
    assert al_u1.stride(0) % 16 != 0 and al_u2.stride(0) % 16 != 0

    ref_al = base_al.float().log_softmax(dim=-1).gather(-1, ids_al[:, None]).squeeze(-1)
    for split_max_rows in (4096, 1):
        out_al = torch.empty((rows,), dtype=torch.float32, device=device)
        out_al_p16 = torch.empty((rows,), dtype=torch.float32, device=device)
        out_al_u1 = torch.empty((rows,), dtype=torch.float32, device=device)
        out_al_u2 = torch.empty((rows,), dtype=torch.float32, device=device)
        for view, buf in (
            (base_al, out_al),
            (al_pad16, out_al_p16),
            (al_u1, out_al_u1),
            (al_u2, out_al_u2),
        ):
            sel.launch_sm100_selected_logprobs(
                view,
                ids_al,
                buf,
                num_token_ids=1,
                max_contiguous_4=True,
                scalar_topk=True,
                split_max_rows=split_max_rows,
            )
        assert torch.isfinite(out_al_u1).all()
        assert torch.equal(out_al_p16, out_al)
        assert torch.equal(out_al_u1, out_al_u2)
        torch.testing.assert_close(out_al_u1, out_al, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(out_al_u1, ref_al, atol=2e-6, rtol=1e-6)
