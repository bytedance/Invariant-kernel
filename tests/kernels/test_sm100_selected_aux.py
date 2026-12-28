# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Same-pass entropy / sum(p^2) for the SM100 selected-logprob kernels.

CPU contracts pin the dispatch; the SM100 tests pin that the selected log-probabilities keep
the bits of ``sm100_selected``, that the auxiliary metrics are batch- and chunk-invariant and
accurate against an FP64 reference, and that the joint VJP passes Gate 2.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp, cosine_f64
from invariant_kernel.kernels.common.logprob import sm100_selected as sel
from invariant_kernel.kernels.common.logprob import sm100_selected_aux as aux

_ENTROPY_ABS_TOL = 2e-5
_SUM_PI_SQUARED_REL_TOL = 1e-5
_GATE2_COS = 0.99999


# ---------------------------------------------------------------------------
# CPU contracts (default ``pytest --contract``)
# ---------------------------------------------------------------------------
@pytest.mark.kernel
@pytest.mark.contract
def test_aux_unaligned_stride_wrappers_suppress_stride_specialization() -> None:
    pairs = (
        (
            aux._sm100_tile_exp_sum_aux_unaligned_stride_kernel,
            aux._sm100_tile_exp_sum_aux_kernel,
            {"num_rows", "logits_stride"},
        ),
        (
            aux._sm100_selected_logprob_aux_unaligned_stride_kernel,
            aux._sm100_selected_logprob_aux_kernel,
            {"logits_stride"},
        ),
    )
    for unaligned, aligned, required in pairs:
        assert unaligned is not aligned and unaligned.fn is aligned.fn
        assert required.issubset(set(getattr(unaligned, "do_not_specialize", ()) or ()))

    import inspect

    aux_src = inspect.getsource(aux._sm100_tile_exp_sum_aux_kernel.fn)
    assert "tile.to(tl.int64) * BLOCK_SIZE < vocab_size" in aux_src


@pytest.mark.kernel
@pytest.mark.contract
def test_aux_dispatch_reuses_max_kernels_and_routes_like_the_selected_launchers_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []

    class _Spy:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, _grid):
            def _launch(*_args, **kwargs) -> None:
                calls.append((self.tag, kwargs))

            return _launch

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    for attr in (
        "_sm100_tile_max_kernel",
        "_sm100_tempered_tile_max_kernel",
        "_sm100_fold_max_kernel",
        "_sm100_tile_exp_sum_aux_kernel",
        "_sm100_tile_exp_sum_aux_unaligned_stride_kernel",
        "_sm100_fold_selected_logprob_aux_vec_kernel",
        "_sm100_selected_logprob_aux_kernel",
        "_sm100_selected_logprob_aux_unaligned_stride_kernel",
    ):
        monkeypatch.setattr(aux, attr, _Spy(attr))
    cfgs = dict(sel._SPLIT_TILE_CONFIGS)
    cfgs[2048] = (2, 2, 1, 2, 2, 1, 2)
    cfgs[1002] = (2, 2, 1, 2, 2, 1, 2)
    monkeypatch.setattr(sel, "_SPLIT_TILE_CONFIGS", cfgs)

    ids = torch.zeros((4,), dtype=torch.int64)
    temps = torch.ones((4,), dtype=torch.float32)
    out, ent, sq = (torch.empty((4,), dtype=torch.float32) for _ in range(3))
    aligned = torch.zeros((4, 2048), dtype=torch.bfloat16)

    def tags() -> list[str]:
        return [tag for tag, _ in calls]

    # Split route, untempered: the selected launcher's max kernels, then the aux exp-sum + fold.
    calls.clear()
    aux.launch_sm100_selected_logprobs_aux(aligned, ids, out, ent, max_contiguous_4=False)
    assert tags() == [
        "_sm100_tile_max_kernel",
        "_sm100_fold_max_kernel",
        "_sm100_tile_exp_sum_aux_kernel",
        "_sm100_fold_selected_logprob_aux_vec_kernel",
    ]
    exp_sum = calls[2][1]
    assert exp_sum["MAX_CONTIGUOUS_4"] is False and exp_sum["TEMPERED"] is False
    assert exp_sum["WITH_SUM_PI_SQUARED"] is False

    # Tempered: tempered max kernel and the tempered launcher's 4-lane exp-sum assignment.
    calls.clear()
    aux.launch_sm100_selected_logprobs_aux(
        aligned, ids, out, ent, max_contiguous_4=False, temperatures=temps, sum_pi_squared=sq
    )
    assert tags()[0] == "_sm100_tempered_tile_max_kernel"
    exp_sum = calls[2][1]
    assert exp_sum["MAX_CONTIGUOUS_4"] is True and exp_sum["TEMPERED"] is True
    assert exp_sum["WITH_SUM_PI_SQUARED"] is True

    # A fused-GEMM row max skips both max kernels, and is an untempered quantity.
    calls.clear()
    aux.launch_sm100_selected_logprobs_aux(
        aligned, ids, out, ent, max_contiguous_4=True, precomputed_row_max=out
    )
    assert tags() == ["_sm100_tile_exp_sum_aux_kernel", "_sm100_fold_selected_logprob_aux_vec_kernel"]
    with pytest.raises(ValueError, match="precomputed_row_max"):
        aux.launch_sm100_selected_logprobs_aux(
            aligned, ids, out, ent, max_contiguous_4=True, temperatures=temps,
            precomputed_row_max=out,
        )

    # Above split_max_rows, and on single-tile vocabularies (V <= 1024): one CTA per row.
    calls.clear()
    aux.launch_sm100_selected_logprobs_aux(
        aligned, ids, out, ent, max_contiguous_4=True, split_max_rows=1
    )
    assert tags() == ["_sm100_selected_logprob_aux_kernel"]
    calls.clear()
    aux.launch_sm100_selected_logprobs_aux(
        torch.zeros((4, 1024), dtype=torch.bfloat16), ids, out, ent, max_contiguous_4=True
    )
    assert tags() == ["_sm100_selected_logprob_aux_kernel"]

    # Prime tile-count vocabularies such as DeepSeek-V4.1 (V=129,280 -> 127 tiles, 64x2=128)
    # resolve via _resolve_split_tile_cfg onto the multi-CTA split route with tail-tile guard.
    assert aux._split_geometry(129280, 4, aux.DEFAULT_SPLIT_MAX_ROWS) == (127, 64, 2, 64)
    assert aux._split_geometry(129280, 128, aux.DEFAULT_SPLIT_MAX_ROWS) == (127, 16, 8, 16)
    calls.clear()
    aux.launch_sm100_selected_logprobs_aux(
        torch.zeros((4, 129280), dtype=torch.bfloat16), ids, out, ent, max_contiguous_4=True
    )
    assert tags() == [
        "_sm100_tile_max_kernel",
        "_sm100_fold_max_kernel",
        "_sm100_tile_exp_sum_aux_kernel",
        "_sm100_fold_selected_logprob_aux_vec_kernel",
    ]
    assert calls[2][1]["TILES_PER_CTA"] == 2 and calls[3][1]["NUM_TILES"] == 127

    # vocab % 16 != 0, contiguous or as a padded-stride view: the unaligned-stride wrappers.
    contiguous = torch.zeros((4, 1002), dtype=torch.bfloat16)
    padded_view = torch.zeros((4, 1008), dtype=torch.bfloat16)[:, :1002]
    for logits in (contiguous, padded_view):
        calls.clear()
        aux.launch_sm100_selected_logprobs_aux(logits, ids, out, ent, max_contiguous_4=False)
        assert "_sm100_tile_exp_sum_aux_unaligned_stride_kernel" in tags()
        assert "_sm100_tile_exp_sum_aux_kernel" not in tags()
        calls.clear()
        aux.launch_sm100_selected_logprobs_aux(
            logits, ids, out, ent, max_contiguous_4=False, split_max_rows=1
        )
        assert tags() == ["_sm100_selected_logprob_aux_unaligned_stride_kernel"]

    # Empty input launches nothing.
    calls.clear()
    aux.launch_sm100_selected_logprobs_aux(
        aligned[:0], ids[:0], out[:0], ent[:0], max_contiguous_4=True
    )
    assert calls == []


@pytest.mark.kernel
@pytest.mark.contract
def test_aux_vjp_rejects_unsupported_arguments_cpu() -> None:
    rows = torch.zeros((2,), dtype=torch.float32)
    labels = torch.zeros((2,), dtype=torch.int64)
    with pytest.raises(ValueError, match="CUDA BF16/FP32 logits"):
        aux.selected_logprob_aux_vjp_fast(
            torch.zeros((2, 8), dtype=torch.bfloat16), labels, rows, rows, rows
        )


@pytest.mark.kernel
@pytest.mark.contract
def test_chunked_lm_head_module_forwards_the_metric_flags_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel import nn as ik_nn
    from invariant_kernel.nn import modules as nn_modules

    head = ik_nn.InvariantChunkedLMHead(8, 32, chunk_size=4)
    hidden = torch.zeros((3, 8), dtype=torch.bfloat16)
    labels = torch.zeros((3,), dtype=torch.int64)
    seen: dict = {}

    def _fake_head(hidden_states, weight, labels, **kwargs):
        seen.update(kwargs)
        return "scores"

    monkeypatch.setattr(nn_modules, "chunked_selected_lm_head", _fake_head)
    assert head(hidden, labels) == "scores"
    assert seen["calculate_entropy"] is False and seen["calculate_sum_pi_squared"] is False
    assert head(hidden, labels, calculate_entropy=True, calculate_sum_pi_squared=True) == "scores"
    assert seen["calculate_entropy"] is True and seen["calculate_sum_pi_squared"] is True
    assert seen["chunk_size"] == 4
    # The metrics come out of the selected-logprob pass, so dense logits cannot carry them.
    for flags in ({"calculate_entropy": True}, {"calculate_sum_pi_squared": True}):
        with pytest.raises(ValueError, match="require labels"):
            head(hidden, **flags)


# ---------------------------------------------------------------------------
# SM100 device contracts
# ---------------------------------------------------------------------------
def _reference_selected(logits, ids, temps, max_contiguous_4):
    out = torch.empty(ids.shape, dtype=torch.float32, device=logits.device)
    if temps is None:
        sel.launch_sm100_selected_logprobs(
            logits, ids, out, num_token_ids=1, max_contiguous_4=max_contiguous_4, scalar_topk=True
        )
    else:
        sel.launch_sm100_tempered_selected_logprobs(logits, ids, temps, out)
    return out


def _launch_aux(logits, ids, temps, max_contiguous_4, *, with_sum_pi_squared=True, **kwargs):
    rows = ids.shape[0]
    out = torch.empty((rows,), dtype=torch.float32, device=logits.device)
    entropy = torch.empty_like(out)
    sum_pi_squared = torch.empty_like(out) if with_sum_pi_squared else None
    aux.launch_sm100_selected_logprobs_aux(
        logits, ids, out, entropy, max_contiguous_4=max_contiguous_4,
        sum_pi_squared=sum_pi_squared, temperatures=temps, **kwargs,
    )
    return out, entropy, sum_pi_squared


def _fp64_metrics(logits, temps):
    entropies, squares = [], []
    for start in range(0, logits.shape[0], 256):
        block = logits[start : start + 256].float()
        if temps is not None:
            block = block / temps[start : start + 256, None]  # FP32 RN division, as the kernel
        logp = torch.log_softmax(block.double(), dim=-1)
        prob = logp.exp()
        entropies.append(-(prob * logp.masked_fill(torch.isneginf(logp), 0.0)).sum(-1))
        squares.append((prob * prob).sum(-1))
    return torch.cat(entropies), torch.cat(squares)


def _make_logits(rows, vocab, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = (torch.randn((rows, vocab), device="cuda", generator=gen) * 3.0).to(dtype)
    logits[:, ::7][:, :50] = float("-inf")  # suppressed vocabulary entries
    ids = torch.randint(0, vocab, (rows,), device="cuda", generator=gen)
    ids[::11] = -100
    ids[min(5, rows - 1)] = -1
    temps = torch.rand((rows,), device="cuda", generator=gen) * 1.5 + 0.3
    return logits, ids, temps


_FORWARD_CASES = [
    # vocab, dtype, tempered, max_contiguous_4
    pytest.param(248320, torch.bfloat16, False, False, id="q38-bf16"),
    pytest.param(248320, torch.bfloat16, False, True, id="q35-bf16"),
    pytest.param(248320, torch.bfloat16, True, True, id="q35-bf16-tempered"),
    pytest.param(154880, torch.bfloat16, True, True, id="glm5-bf16-tempered"),
    pytest.param(129280, torch.bfloat16, False, True, id="dsv41-bf16"),
    pytest.param(129280, torch.bfloat16, True, True, id="dsv41-bf16-tempered"),
    pytest.param(50257, torch.bfloat16, False, False, id="unaligned-bf16"),
    pytest.param(50257, torch.bfloat16, True, True, id="unaligned-bf16-tempered"),
    pytest.param(248320, torch.float32, True, True, id="q35-fp32-tempered", marks=pytest.mark.full),
    pytest.param(154880, torch.bfloat16, False, True, id="glm5-bf16", marks=pytest.mark.full),
    pytest.param(151936, torch.bfloat16, False, False, id="general-bf16", marks=pytest.mark.full),
    pytest.param(151936, torch.float32, False, False, id="general-fp32", marks=pytest.mark.full),
    pytest.param(1000, torch.float32, True, True, id="small-fp32-tempered", marks=pytest.mark.full),
]


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize(("vocab", "dtype", "tempered", "max_contiguous_4"), _FORWARD_CASES)
def test_sm100_aux_keeps_selected_bits_and_metrics_are_batch_invariant(
    vocab: int, dtype: torch.dtype, tempered: bool, max_contiguous_4: bool
) -> None:
    require_sm100()
    # 4097 rows cross both the 64-row grid switch and the 4096-row split limit.
    full_rows = 4097 if dtype is torch.bfloat16 else 300
    logits, ids, temps = _make_logits(full_rows, vocab, dtype, seed=vocab + full_rows)
    temps = temps if tempered else None
    lanes_4 = max_contiguous_4 and vocab % 4 == 0 and logits.data_ptr() % 16 == 0
    full = _launch_aux(logits, ids, temps, lanes_4)
    for rows in (1, 31, 64, 65, 300, 4096, 4097):
        if rows > full_rows:
            continue
        sub_logits = logits[:rows].contiguous()
        sub_ids = ids[:rows].contiguous()
        sub_temps = None if temps is None else temps[:rows].contiguous()
        label = f"V={vocab} rows={rows} tempered={tempered}"
        expected = _reference_selected(sub_logits, sub_ids, sub_temps, lanes_4)
        selected, entropy, sum_pi_squared = _launch_aux(sub_logits, sub_ids, sub_temps, lanes_4)
        assert_zero_ulp(selected, expected, label=f"selected {label}")
        assert_zero_ulp(entropy, full[1][:rows], label=f"entropy batch invariance {label}")
        assert_zero_ulp(sum_pi_squared, full[2][:rows], label=f"sum_pi_squared batch invariance {label}")
        selected_only_entropy, entropy_only, _ = _launch_aux(
            sub_logits, sub_ids, sub_temps, lanes_4, with_sum_pi_squared=False
        )
        assert_zero_ulp(selected_only_entropy, expected, label=f"selected (entropy only) {label}")
        assert_zero_ulp(entropy_only, entropy, label=f"entropy (entropy only) {label}")

    want_entropy, want_squares = _fp64_metrics(logits, temps)
    assert torch.isfinite(full[1]).all() and torch.isfinite(full[2]).all()
    assert float((full[1].double() - want_entropy).abs().max()) < _ENTROPY_ABS_TOL
    assert float(((full[2].double() - want_squares).abs() / want_squares).max()) < _SUM_PI_SQUARED_REL_TOL


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("vocab", [248320, 50257])
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_aux_metrics_on_peaked_rows(vocab: int, tempered: bool) -> None:
    """Trained policies are peaked (median entropy near zero): the metrics must stay accurate,
    and ``log(S) - A / S`` with ``S >= 1`` and ``A <= 0`` can never go negative."""
    require_sm100()
    rows = 320
    gen = torch.Generator(device="cuda").manual_seed(vocab)
    logits = torch.randn((rows, vocab), device="cuda", generator=gen) * 2.0
    ids = torch.randint(0, vocab, (rows,), device="cuda", generator=gen)
    row_index = torch.arange(rows, device="cuda")
    # The sampled token leads by 0 .. 45 nats, from a flat row to a one-hot one.
    logits[row_index, ids] += torch.linspace(0.0, 45.0, rows, device="cuda")
    logits = logits.bfloat16()
    temps = (torch.rand((rows,), device="cuda", generator=gen) + 0.5) if tempered else None
    lanes_4 = vocab % 4 == 0
    selected, entropy, sum_pi_squared = _launch_aux(logits, ids, temps, lanes_4)
    assert_zero_ulp(selected, _reference_selected(logits, ids, temps, lanes_4), label="peaked selected")
    want_entropy, want_squares = _fp64_metrics(logits, temps)
    assert float(want_entropy.min()) < 1e-6 < 1.0 < float(want_entropy.max())
    assert torch.isfinite(entropy).all() and torch.isfinite(sum_pi_squared).all()
    assert bool((entropy >= 0).all())
    assert float((entropy.double() - want_entropy).abs().max()) < _ENTROPY_ABS_TOL
    assert float(((sum_pi_squared.double() - want_squares).abs() / want_squares).max()) < 5e-5


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
def test_sm100_aux_accepts_a_precomputed_row_max() -> None:
    require_sm100()
    logits, ids, _ = _make_logits(512, 248320, torch.bfloat16, seed=7)
    row_max = logits.float().max(dim=-1).values
    scanned = _launch_aux(logits, ids, None, True)
    fused = _launch_aux(logits, ids, None, True, precomputed_row_max=row_max)
    for name, left, right in zip(("selected", "entropy", "sum_pi_squared"), fused, scanned):
        assert_zero_ulp(left, right, label=f"precomputed_row_max {name}")


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("vocab", [248320, pytest.param(154880, marks=pytest.mark.full), 1000])
@pytest.mark.parametrize("tempered", [False, True])
@pytest.mark.parametrize("with_sum_pi_squared", [False, True])
def test_sm100_aux_vjp_gate2_and_in_place(
    vocab: int, tempered: bool, with_sum_pi_squared: bool
) -> None:
    require_sm100()
    rows = 96 if vocab > 100000 else 300
    logits, ids, temps = _make_logits(rows, vocab, torch.bfloat16, seed=vocab + int(tempered))
    ids = ids.clamp(min=0)
    row_index = torch.arange(rows, device="cuda")
    logits[row_index, ids] = logits[row_index, ids].clamp(min=-50.0)  # finite targets
    temps = temps if tempered else None
    gen = torch.Generator(device="cuda").manual_seed(11)
    grads = [torch.randn((rows,), device="cuda", generator=gen) for _ in range(3)]
    _, entropy, sum_pi_squared = _launch_aux(logits, ids, temps, True)
    kwargs = dict(temperatures=temps)
    if with_sum_pi_squared:
        kwargs.update(grad_sum_pi_squared=grads[2], sum_pi_squared=sum_pi_squared)
    actual = aux.selected_logprob_aux_vjp_fast(logits, ids, grads[0], grads[1], entropy, **kwargs)

    leaf = logits.double().requires_grad_(True)
    scaled = leaf if temps is None else leaf / temps.double()[:, None]
    logp = torch.log_softmax(scaled, dim=-1)
    prob = logp.exp()
    loss = (logp.gather(1, ids[:, None])[:, 0] * grads[0].double()).sum()
    loss = loss + (-(prob * logp.masked_fill(torch.isneginf(logp), 0.0)).sum(-1) * grads[1].double()).sum()
    if with_sum_pi_squared:
        loss = loss + ((prob * prob).sum(-1) * grads[2].double()).sum()
    expected = torch.autograd.grad(loss, leaf)[0].masked_fill(torch.isneginf(logits), 0.0)

    assert actual.dtype is torch.bfloat16 and torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[torch.isneginf(logits)]) == 0
    assert cosine_f64(actual, expected) >= _GATE2_COS

    in_place = logits.clone()
    returned = aux.selected_logprob_aux_vjp_fast(
        in_place, ids, grads[0], grads[1], entropy, out=in_place, **kwargs
    )
    assert returned is in_place
    assert_zero_ulp(in_place, actual, label="in-place aux VJP")


# Rows of ``_make_edge_rows``.
_ROW_ALL_MASKED, _ROW_NAN, _ROW_SINGLE, _ROW_POS_INF = 3, 5, 7, 9
_ROW_LABEL_MINUS_1, _ROW_LABEL_MINUS_100, _ROW_MASKED_TARGET = 11, 12, 13
_NON_FINITE_ROWS = (_ROW_ALL_MASKED, _ROW_NAN, _ROW_POS_INF)


def _make_edge_rows(vocab: int, dtype: torch.dtype, seed: int):
    """Ordinary rows plus the degenerate ones a scoring batch can carry."""
    rows = 70
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = (torch.randn((rows, vocab), device="cuda", generator=gen) * 3.0).to(dtype)
    ids = torch.randint(0, vocab, (rows,), device="cuda", generator=gen)
    logits[:, 200:260] = float("-inf")  # suppressed vocabulary entries on every row
    ids[(ids >= 200) & (ids < 260)] = 0
    logits[_ROW_ALL_MASKED] = float("-inf")
    logits[_ROW_NAN, 100] = float("nan")
    logits[_ROW_SINGLE] = float("-inf")
    logits[_ROW_SINGLE, 42] = 1.5
    ids[_ROW_SINGLE] = 42
    logits[_ROW_POS_INF, 17] = float("inf")
    ids[_ROW_LABEL_MINUS_1] = -1
    ids[_ROW_LABEL_MINUS_100] = -100
    ids[_ROW_MASKED_TARGET] = 230
    temps = torch.rand((rows,), device="cuda", generator=gen) + 0.5
    return logits, ids, temps


def _nan_rows(values: torch.Tensor) -> list[int]:
    return torch.nonzero(values.float().isnan().reshape(values.shape[0], -1).any(dim=1)).flatten().tolist()


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("vocab", [248320, 50257])
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_aux_degenerate_rows_follow_the_selected_kernels(vocab: int, tempered: bool) -> None:
    require_sm100()
    logits, ids, temps = _make_edge_rows(vocab, torch.bfloat16, seed=vocab)
    temps = temps if tempered else None
    lanes_4 = vocab % 4 == 0
    selected, entropy, sum_pi_squared = _launch_aux(logits, ids, temps, lanes_4)
    # Same bits as the selected-only kernels on every row, NaN and -inf results included.
    assert_zero_ulp(selected, _reference_selected(logits, ids, temps, lanes_4), label="edge rows")

    # A row the log-probability cannot normalize (all masked, NaN, +inf) has no metric either.
    assert _nan_rows(entropy) == sorted(_NON_FINITE_ROWS)
    assert _nan_rows(sum_pi_squared) == sorted(_NON_FINITE_ROWS)
    # One surviving token is a one-hot distribution.
    assert float(selected[_ROW_SINGLE]) == 0.0
    assert float(entropy[_ROW_SINGLE]) == 0.0 and float(sum_pi_squared[_ROW_SINGLE]) == 1.0
    # A sentinel or suppressed label loses its log-probability, not the row's metrics.
    for row in (_ROW_LABEL_MINUS_1, _ROW_LABEL_MINUS_100, _ROW_MASKED_TARGET):
        assert float(selected[row]) == float("-inf")
    finite = torch.ones((logits.shape[0],), dtype=torch.bool, device="cuda")
    finite[list(_NON_FINITE_ROWS)] = False
    want_entropy, want_squares = _fp64_metrics(logits, temps)
    assert float((entropy.double() - want_entropy)[finite].abs().max()) < _ENTROPY_ABS_TOL
    assert float(((sum_pi_squared.double() - want_squares).abs() / want_squares)[finite].max()) < 5e-5


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("vocab", [248320, pytest.param(154880, marks=pytest.mark.full), 50257])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_aux_vjp_rows_without_aux_cotangent_reduce_to_the_selected_vjp(
    vocab: int, dtype: torch.dtype, tempered: bool
) -> None:
    """Requesting a metric must not change the gradient of a loss that does not use it."""
    require_sm100()
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp_fast,
        selected_logprob_tempered_vjp_fast,
    )

    logits, ids, temps = _make_edge_rows(vocab, dtype, seed=vocab + 1)
    temps = temps if tempered else None
    rows = logits.shape[0]
    _, entropy, sum_pi_squared = _launch_aux(logits, ids, temps, False)
    gen = torch.Generator(device="cuda").manual_seed(5)
    grad = torch.randn((rows,), device="cuda", generator=gen)
    zeros = torch.zeros_like(grad)
    if temps is None:
        selected = selected_logprob_logits_vjp_fast(logits, ids, grad)
    else:
        selected = selected_logprob_tempered_vjp_fast(logits, ids, grad, temps)

    def close_to_selected(joint: torch.Tensor, reference: torch.Tensor) -> None:
        # The forward metric of a NaN-logit row is NaN; with a zero cotangent it must not leak.
        assert _nan_rows(joint) == _nan_rows(reference)
        both = ~(joint.float().isnan() | reference.float().isnan())
        # Same exponent, pinned with explicit ``tl.fma``: the selected-only bits.
        assert_zero_ulp(joint[both], reference[both], label="aux VJP without aux cotangent")

    close_to_selected(
        aux.selected_logprob_aux_vjp_fast(logits, ids, grad, zeros, entropy, temperatures=temps),
        selected,
    )
    close_to_selected(
        aux.selected_logprob_aux_vjp_fast(
            logits, ids, grad, zeros, entropy, grad_sum_pi_squared=zeros,
            sum_pi_squared=sum_pi_squared, temperatures=temps,
        ),
        selected,
    )
    # The gate is per row: odd rows ask for no auxiliary gradient and keep the selected VJP.
    alternating = grad.clone()
    alternating[1::2] = 0.0
    joint = aux.selected_logprob_aux_vjp_fast(
        logits, ids, grad, alternating, entropy, grad_sum_pi_squared=alternating,
        sum_pi_squared=sum_pi_squared, temperatures=temps,
    )
    close_to_selected(joint[1::2], selected[1::2])

    # With auxiliary cotangents everywhere, exactly the rows without a forward metric are NaN,
    # and rows with nothing to differentiate stay zero.
    joint = aux.selected_logprob_aux_vjp_fast(
        logits, ids, grad, grad, entropy, grad_sum_pi_squared=grad,
        sum_pi_squared=sum_pi_squared, temperatures=temps,
    )
    assert _nan_rows(joint) == [_ROW_NAN, _ROW_POS_INF]
    assert torch.count_nonzero(joint[_ROW_ALL_MASKED]) == 0
    # A one-hot row has zero gradient; ``p`` is ``1`` only up to FP32 rounding of the row
    # statistics, in this kernel as in the selected-only VJPs.
    one_hot_bound = 2e-6 * abs(float(grad[_ROW_SINGLE]))
    assert float(joint[_ROW_SINGLE].float().abs().max()) <= one_hot_bound
    assert float(selected[_ROW_SINGLE].float().abs().max()) <= one_hot_bound
    assert torch.count_nonzero(joint[:, 200:260].nan_to_num(0.0)) == 0
    for row in (_ROW_LABEL_MINUS_1, _ROW_LABEL_MINUS_100, _ROW_MASKED_TARGET):
        assert torch.isfinite(joint[row]).all() and torch.count_nonzero(joint[row]) > 0


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("temperature", [0.7, 3e-3, 1e-3, 3e-4, 1e-8])
def test_sm100_aux_vjp_keeps_the_row_maximum_at_small_temperatures(
    dtype: torch.dtype, temperature: float
) -> None:
    """``p`` of the row maximum stays consistent with the statistics pass at any temperature.

    Both passes take the gap to the row maximum in logit units and scale it afterwards, so
    the maximum's exponent is exactly zero in each. Shifting the scaled logit instead leaves
    the rounding residual of ``max(logit) / T`` (half an ULP of it at most) in the
    statistics, and a write pass that does not reproduce it is off by ``2^residual`` on the
    row maximum: invisible at sampling temperatures, a wrong gradient below ``T ~ 1e-2``
    when ``1 / T`` is inexact in FP32, and ``1e27`` at the ``1e-8`` clamp of a greedy row.

    The metric gradients are checked with the metrics of the distribution the VJP
    differentiates, ``softmax(gap * (1 / T))``. The forward pass reports those of
    ``softmax(RN32(logit / T))``, which rounds each scaled logit separately: for FP32 logits
    a few temperatures apart at ``T = 1e-3`` the two entropies differ by ``1e-4``, and that
    difference times ``p`` would show up in the gradient. Half the rows hold such near-ties
    (exact ties once the dtype cannot resolve the gap), so the case does not depend on the
    random stream, which is drawn on the CPU to be the same on every GPU.
    """
    require_sm100()
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_tempered_vjp_fast,
    )

    rows, vocab = 32, 248320
    gen = torch.Generator().manual_seed(5)
    logits = torch.randn((rows, vocab), generator=gen) * 2.0 + 10.0
    # The second half: a runner-up 0.5..8 temperatures below the row maximum, a third token
    # twice as far.
    near = torch.arange(rows // 2, rows)
    gaps = torch.linspace(0.5, 8.0, near.numel()) * temperature
    top = logits[near].max(dim=-1).values
    logits[near, 9000] = top - gaps
    logits[near, 123456] = top - 2.0 * gaps
    logits = logits.to(dtype).cuda()
    ids = torch.randint(0, vocab, (rows,), generator=gen).cuda()
    # Even rows score their own maximum: at a small temperature the true gradient there is 0
    # unless the row is tied.
    ids[::2] = logits[::2].float().argmax(dim=-1)
    temps = torch.full((rows,), temperature, device="cuda")
    inv_t = (1.0 / temps).double()[:, None]
    _, entropy, sum_pi_squared = _launch_aux(logits, ids, temps, True)
    grad = torch.randn((rows,), generator=gen).cuda()
    zeros, ones = torch.zeros_like(grad), torch.ones_like(grad)
    rel_tol = 2.0**-7 if dtype is torch.bfloat16 else 2.0**-18

    # A loss that ignores the metrics gets the selected-only gradient, zeros included.
    selected = selected_logprob_tempered_vjp_fast(logits, ids, grad, temps).double()
    for with_sq in (False, True):
        kwargs = dict(temperatures=temps)
        if with_sq:
            kwargs.update(grad_sum_pi_squared=zeros, sum_pi_squared=sum_pi_squared)
        joint = aux.selected_logprob_aux_vjp_fast(logits, ids, grad, zeros, entropy, **kwargs)
        assert torch.isfinite(joint).all()
        assert bool(((joint.double() - selected).abs() <= rel_tol * selected.abs()).all())

    # Each metric alone, against FP64 on the distribution the VJP uses (``logit * (1 / T)``),
    # in units of ``d / dz`` so one bound serves every temperature. The metrics it is given
    # are those of that distribution too.
    leaf = (logits.double() * inv_t).requires_grad_(True)
    logp = torch.log_softmax(leaf, dim=-1)
    prob = logp.exp()
    vjp_entropy = -(prob * logp.masked_fill(prob == 0, 0.0)).sum(-1)
    vjp_squares = (prob * prob).sum(-1)
    want_entropy = torch.autograd.grad(vjp_entropy.sum(), leaf, retain_graph=True)[0]
    want_squares = torch.autograd.grad(vjp_squares.sum(), leaf)[0]
    vjp_entropy, vjp_squares = vjp_entropy.detach().float(), vjp_squares.detach().float()
    got_entropy = aux.selected_logprob_aux_vjp_fast(
        logits, ids, zeros, ones, vjp_entropy, temperatures=temps
    )
    got_squares = aux.selected_logprob_aux_vjp_fast(
        logits, ids, zeros, zeros, vjp_entropy, grad_sum_pi_squared=ones,
        sum_pi_squared=vjp_squares, temperatures=temps,
    )
    for name, got, want in (
        ("entropy", got_entropy, want_entropy),
        ("sum_pi_squared", got_squares, want_squares),
    ):
        assert torch.isfinite(got).all(), name
        error = (got.double() / inv_t - want).abs()
        assert bool((error <= rel_tol * want.abs() + 2e-5).all()), (name, float(error.max()))


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sm100_tempered_vjps_are_exact_on_one_hot_rows_at_the_greedy_clamp(
    dtype: torch.dtype,
) -> None:
    """A one-hot row scoring its own maximum has zero gradient for any size of that maximum.

    At ``T = 1e-8`` a row maximum of ``21.5`` puts ``logit / T`` at ``2^31``, where half an
    ULP is ``128`` nats. A statistics pass that exponentiates the rounding residual of
    ``max / T`` gets ``inf`` or ``0`` from there on (``30.5 * 1e8`` rounds down by ``128``,
    ``31.5 * 1e8`` up): ``1e8`` and ``-inf`` selected-only gradients, NaN entropy gradients,
    on rows whose forward values are exact.
    """
    require_sm100()
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_tempered_vjp_fast,
    )

    vocab = 248320
    # The two reported maxima, then every BF16 value in [1, 64): ``max / T`` from below
    # ``2^31`` (``21.5``) to above ``2^32`` (``43``).
    swept = torch.arange(1.0, 64.0, 0.125).bfloat16().float().unique()
    peaks = torch.cat([torch.tensor([30.5, 31.5]), swept]).cuda()
    count = peaks.numel()
    rows = 2 * count
    # First half: the maximum over zeros. Second half: a negative maximum over ``-100``.
    logits = torch.zeros((rows, vocab), device="cuda")
    logits[count:] = -100.0
    gen = torch.Generator(device="cuda").manual_seed(3)
    ids = torch.randint(0, vocab, (rows,), device="cuda", generator=gen)
    row_index = torch.arange(rows, device="cuda")
    logits[row_index, ids] = torch.cat([peaks, -peaks])
    logits = logits.to(dtype)
    temps = torch.full((rows,), 1e-8, device="cuda")

    selected, entropy, sum_pi_squared = _launch_aux(logits, ids, temps, True)
    assert torch.count_nonzero(selected) == 0 and torch.count_nonzero(entropy) == 0
    assert bool((sum_pi_squared == 1.0).all())

    grad = torch.randn((rows,), device="cuda", generator=gen)
    zeros = torch.zeros_like(grad)

    def assert_zero_gradient(name: str, dz: torch.Tensor) -> None:
        wrong = ((dz != 0) | ~torch.isfinite(dz)).any(dim=1)
        maxima = logits[row_index, ids][wrong].float().tolist()
        assert not maxima, f"{name}: non-zero or non-finite gradient at row maxima {maxima[:8]}"

    assert_zero_gradient(
        "selected-only", selected_logprob_tempered_vjp_fast(logits, ids, grad, temps)
    )
    for name, cotangents in (
        ("joint, selected", (grad, zeros, zeros)),
        ("joint, entropy", (zeros, grad, zeros)),
        ("joint, sum_pi_squared", (zeros, zeros, grad)),
        ("joint, all", (grad, grad, grad)),
    ):
        assert_zero_gradient(
            name,
            aux.selected_logprob_aux_vjp_fast(
                logits, ids, cotangents[0], cotangents[1], entropy,
                grad_sum_pi_squared=cotangents[2], sum_pi_squared=sum_pi_squared,
                temperatures=temps,
            ),
        )


_FINITE_SUPPRESSION_CASES = [
    # temperature, fill
    pytest.param(None, torch.finfo(torch.bfloat16).min, id="untempered-bf16-min"),
    pytest.param(1.0, torch.finfo(torch.bfloat16).min, id="T1-bf16-min"),
    pytest.param(0.7, torch.finfo(torch.bfloat16).min, id="T0.7-bf16-min"),
    pytest.param(0.7, -1e31, id="T0.7-1e31"),
    pytest.param(1e-8, -1e31, id="greedy-1e31"),
]


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize(("temperature", "fill"), _FINITE_SUPPRESSION_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sm100_aux_vjp_finite_suppressed_logits_act_like_masked_ones(
    temperature: float | None, fill: float, dtype: torch.dtype
) -> None:
    """A logit suppressed with a large finite value has zero probability and zero gradient.

    Its ``p`` underflows to ``0`` like a ``-inf`` entry's, but the entry is not masked out,
    and once its exponent overflows to ``-inf`` (``finfo.min * log2(e)``, ``-1e31 / 1e-8``)
    the entropy term is ``0 * -inf`` unless it is gated on ``p``. Whole statistics tiles of
    such values also make a suppressed value the running maximum of its tile.
    """
    require_sm100()
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp_fast,
        selected_logprob_tempered_vjp_fast,
    )

    rows, vocab = 8, 248320
    gen = torch.Generator().manual_seed(29)  # CPU stream: the same rows on every GPU model
    base = torch.randn((rows, vocab), generator=gen) * 3.0
    suppressed = torch.zeros((vocab,), dtype=torch.bool)
    suppressed[5::97] = True
    suppressed[: 3 * 8192 + 100] = True  # whole 2048-wide tiles and whole CTAs of the VJP
    allowed = torch.nonzero(~suppressed).flatten()
    ids = allowed[torch.randint(0, allowed.numel(), (rows,), generator=gen)].cuda()
    grads = [torch.randn((rows,), generator=gen).cuda() for _ in range(3)]
    filled = base.masked_fill(suppressed, fill).to(device="cuda", dtype=dtype)
    masked = base.masked_fill(suppressed, float("-inf")).to(device="cuda", dtype=dtype)
    suppressed = suppressed.cuda()
    temps = None if temperature is None else torch.full((rows,), temperature, device="cuda")

    forward = _launch_aux(masked, ids, temps, True)
    for name, got, want in zip(
        ("selected", "entropy", "sum_pi_squared"), _launch_aux(filled, ids, temps, True), forward
    ):
        assert torch.isfinite(got).all(), name
        assert_zero_ulp(got, want, label=f"forward {name} with finite suppression")

    def selected_only(logits: torch.Tensor) -> torch.Tensor:
        if temps is None:
            return selected_logprob_logits_vjp_fast(logits, ids, grads[0])
        return selected_logprob_tempered_vjp_fast(logits, ids, grads[0], temps)

    def joint(logits: torch.Tensor) -> torch.Tensor:
        return aux.selected_logprob_aux_vjp_fast(
            logits, ids, grads[0], grads[1], forward[1], grad_sum_pi_squared=grads[2],
            sum_pi_squared=forward[2], temperatures=temps,
        )

    for name, vjp in (("selected-only", selected_only), ("joint", joint)):
        got, want = vjp(filled), vjp(masked)
        assert torch.isfinite(got).all(), name
        assert torch.count_nonzero(got[:, suppressed]) == 0, name
        assert_zero_ulp(
            got[:, ~suppressed], want[:, ~suppressed], label=f"{name} VJP with finite suppression"
        )


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_chunked_head_aux_sentinel_labels_keep_metric_gradients(tempered: bool) -> None:
    """Rows without a scoreable label still carry entropy, and its gradient ignores the label."""
    require_sm100()
    from invariant_kernel import ops

    rows, vocab, hidden = 257, 248320, 256
    gen = torch.Generator(device="cuda").manual_seed(9)
    h = torch.randn((rows, hidden), device="cuda", generator=gen).bfloat16()
    w = (torch.randn((vocab, hidden), device="cuda", generator=gen) * hidden**-0.5).bfloat16()
    mask = torch.zeros((vocab,), dtype=torch.bool, device="cuda")
    mask[vocab - 243 :] = True
    plain = torch.randint(0, vocab - 243, (rows,), device="cuda", generator=gen)
    sentinel = plain.clone()
    # Ignore index, -1, a masked token and a label past the vocabulary.
    bad = [1, 2, 4, 7]
    sentinel[1], sentinel[2], sentinel[4], sentinel[7] = -100, -1, vocab - 1, vocab + 7
    temps = (torch.rand((rows,), device="cuda", generator=gen) + 0.5) if tempered else None

    def run(labels: torch.Tensor):
        hg = h.clone().requires_grad_(True)
        wg = w.clone().requires_grad_(True)
        lp, entropy, squares = ops.chunked_selected_lm_head(
            hg, wg, labels, temperatures=temps, vocabulary_mask=mask, chunk_size=128,
            calculate_entropy=True, calculate_sum_pi_squared=True,
        )
        d_lp = torch.autograd.grad(lp[torch.isfinite(lp)].sum(), (hg, wg), retain_graph=True)
        d_aux = torch.autograd.grad(entropy.sum() - squares.sum(), (hg, wg))
        return lp, entropy, squares, d_lp, d_aux

    lp_s, entropy_s, squares_s, d_lp_s, d_aux_s = run(sentinel)
    lp_p, entropy_p, squares_p, _, d_aux_p = run(plain)
    assert bool(torch.isneginf(lp_s[bad]).all())
    assert_zero_ulp(entropy_s, entropy_p, label="entropy is label independent")
    assert_zero_ulp(squares_s, squares_p, label="sum_pi_squared is label independent")
    # The selected-logprob gradient skips unscoreable rows; the metric gradient does not.
    assert torch.count_nonzero(d_lp_s[0][bad]) == 0
    assert torch.isfinite(d_lp_s[0]).all() and torch.isfinite(d_lp_s[1]).all()
    for index, name in enumerate(("dh", "dW")):
        assert_zero_ulp(d_aux_s[index], d_aux_p[index], label=f"metric {name} is label independent")
    assert torch.count_nonzero(d_aux_s[0][bad].float().abs().sum(dim=1)) == len(bad)
    assert torch.count_nonzero(d_aux_s[1][mask]) == 0

    # The loss above never hands backward a selected-logprob cotangent on an unscoreable row.
    # Hand it one: backward itself has to drop it, alone and next to the metric cotangents.
    hg = h.clone().requires_grad_(True)
    wg = w.clone().requires_grad_(True)
    lp, entropy, squares = ops.chunked_selected_lm_head(
        hg, wg, sentinel, temperatures=temps, vocabulary_mask=mask, chunk_size=128,
        calculate_entropy=True, calculate_sum_pi_squared=True,
    )
    ones = torch.ones_like(lp)
    scoreable = ones.clone()
    scoreable[bad] = 0.0
    for name, outputs, metric_cotangents in (
        ("alone", [lp], []),
        ("with the metrics", [lp, entropy, squares], [ones, -ones]),
    ):
        got = torch.autograd.grad(outputs, (hg, wg), [ones, *metric_cotangents], retain_graph=True)
        want = torch.autograd.grad(
            outputs, (hg, wg), [scoreable, *metric_cotangents], retain_graph=True
        )
        assert torch.isfinite(got[0]).all() and torch.isfinite(got[1]).all()
        for index, grad_name in enumerate(("dh", "dW")):
            assert_zero_ulp(
                got[index], want[index], label=f"{grad_name} of unscoreable rows, {name}"
            )
        kept = torch.count_nonzero(got[0][bad].float().abs().sum(dim=1))
        assert kept == (len(bad) if metric_cotangents else 0)


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("vocab", [248320, 1000], ids=["split-tile", "one-cta"])
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_aux_unused_sum_pi_squared_slots_take_their_own_buffer(vocab: int, tempered: bool) -> None:
    """Without ``sum_pi_squared`` its writable pointers neither alias an output nor get written.

    The stores behind them are compiled out by ``WITH_SUM_PI_SQUARED``. Were one to slip past
    that switch, it would land in the one-element ``lp_unused`` buffer (and past it), which
    the sentinel shows, and not overwrite ``entropy`` with ``sum(p^2)``.
    """
    require_sm100()
    rows = 300
    assert (aux._split_geometry(vocab, rows, aux.DEFAULT_SPLIT_MAX_ROWS) is None) == (vocab == 1000)
    gen = torch.Generator().manual_seed(vocab)
    logits = (torch.randn((rows, vocab), generator=gen) * 2.0).bfloat16().cuda()
    ids = torch.randint(0, vocab, (rows,), generator=gen).cuda()
    temps = (torch.rand((rows,), generator=gen) + 0.4).cuda() if tempered else None
    want, want_entropy, _ = _launch_aux(logits, ids, temps, True)

    sentinel = -7.0
    workspace = {"lp_unused": torch.full((1,), sentinel, device="cuda")}
    out, entropy, _ = _launch_aux(
        logits, ids, temps, True, with_sum_pi_squared=False, workspace=workspace
    )
    assert workspace["lp_unused"].item() == sentinel
    assert_zero_ulp(out, want, label="selected without sum_pi_squared")
    assert_zero_ulp(entropy, want_entropy, label="entropy without sum_pi_squared")

    # The buffer is the launcher's own, and only a request without sum(p^2) needs it.
    fresh: dict = {}
    _launch_aux(logits, ids, temps, True, with_sum_pi_squared=False, workspace=fresh)
    assert fresh["lp_unused"].numel() == 1
    both: dict = {}
    _launch_aux(logits, ids, temps, True, workspace=both)
    assert "lp_unused" not in both


def _tensors_on_node(output: torch.Tensor) -> list[str]:
    """Names of tensors kept as plain attributes of ``output``'s autograd node."""
    return [name for name, value in vars(output.grad_fn).items() if isinstance(value, torch.Tensor)]


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_aux_vjp_reads_entropy_only_where_its_cotangent_is_nonzero(tempered: bool) -> None:
    """A caller without an entropy output has no forward entropy to pass."""
    require_sm100()
    gen = torch.Generator().manual_seed(53)
    rows, vocab = 96, 248320
    logits = (torch.randn((rows, vocab), generator=gen) * 3).bfloat16().cuda()
    ids = torch.randint(0, vocab, (rows,), generator=gen).cuda()
    temps = (torch.rand((rows,), generator=gen) + 0.4).cuda() if tempered else None
    _, entropy, squares = _launch_aux(logits, ids, temps, True)
    g, g_sq = (torch.randn((rows,), generator=gen).cuda() for _ in range(2))
    g_ent = torch.randn((rows,), generator=gen).cuda()
    g_ent[::2] = 0.0
    junk = entropy.clone()
    junk[::2] = float("nan")

    def vjp(grad_entropy, entropy_values):
        return aux.selected_logprob_aux_vjp_fast(
            logits, ids, g, grad_entropy, entropy_values,
            grad_sum_pi_squared=g_sq, sum_pi_squared=squares, temperatures=temps,
        )

    assert_zero_ulp(vjp(g_ent, junk), vjp(g_ent, entropy), label="entropy of zero-cotangent rows")
    zeros = torch.zeros_like(g_ent)
    assert_zero_ulp(vjp(zeros, zeros), vjp(zeros, entropy), label="no entropy cotangent at all")


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_chunked_selected_lm_head_keeps_no_tensor_on_the_autograd_node(tempered: bool) -> None:
    """A ``sum(p^2)``-only request saves tensors through ``save_for_backward`` alone."""
    require_sm100()
    from invariant_kernel import ops

    gen = torch.Generator().manual_seed(59)
    rows, vocab, hidden = 300, 50257, 768
    h = (torch.randn((rows, hidden), generator=gen) * 0.5).bfloat16().cuda()
    w = (torch.randn((vocab, hidden), generator=gen) * hidden**-0.5).bfloat16().cuda()
    labels = torch.randint(0, vocab, (rows,), generator=gen).cuda()
    mask = torch.zeros((vocab,), dtype=torch.bool, device="cuda")
    mask[5::97] = True
    temps = (torch.rand((rows,), generator=gen) + 0.4).cuda() if tempered else None
    g, g_sq = (torch.randn((rows,), generator=gen).cuda() for _ in range(2))

    def grads(*, save_on_cpu=False, **flags):
        hg, wg = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
        hooks = torch.autograd.graph.save_on_cpu() if save_on_cpu else contextlib.nullcontext()
        with hooks:
            out = ops.chunked_selected_lm_head(
                hg, wg, labels, temperatures=temps, vocabulary_mask=mask, chunk_size=128, **flags
            )
        assert _tensors_on_node(out[-1]) == []
        return torch.autograd.grad([out[0], out[-1]], (hg, wg), [g, g_sq])

    want = grads(calculate_sum_pi_squared=True)
    assert all(torch.isfinite(grad).all() for grad in want)
    for name, got in (
        ("under save_on_cpu", grads(save_on_cpu=True, calculate_sum_pi_squared=True)),
        # The same loss with an entropy output that receives no cotangent.
        ("next to an unused entropy", grads(calculate_entropy=True, calculate_sum_pi_squared=True)),
    ):
        assert_zero_ulp(got[0], want[0], label=f"dh {name}")
        assert_zero_ulp(got[1], want[1], label=f"dw {name}")


@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.gate2
@pytest.mark.parametrize(
    ("vocab", "hidden", "rows"),
    [(248320, 2560, 3000), pytest.param(154880, 2048, 700, marks=pytest.mark.full), (1000, 64, 130)],
)
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_chunked_selected_lm_head_aux_outputs(
    vocab: int, hidden: int, rows: int, tempered: bool
) -> None:
    require_sm100()
    from invariant_kernel import ops

    gen = torch.Generator(device="cuda").manual_seed(vocab + rows)
    h = torch.randn((rows, hidden), device="cuda", generator=gen).bfloat16()
    w = (torch.randn((vocab, hidden), device="cuda", generator=gen) * hidden**-0.5).bfloat16()
    labels = torch.randint(0, vocab, (rows,), device="cuda", generator=gen)
    labels[::13] = -100
    mask = torch.zeros((vocab,), dtype=torch.bool, device="cuda")
    mask[5::97] = True
    temps = (torch.rand((rows,), device="cuda", generator=gen) + 0.4) if tempered else None
    common = dict(temperatures=temps, vocabulary_mask=mask)

    selected = ops.chunked_selected_lm_head(h, w, labels, **common)
    with_aux = ops.chunked_selected_lm_head(
        h, w, labels, calculate_entropy=True, calculate_sum_pi_squared=True, **common
    )
    assert isinstance(with_aux, tuple) and len(with_aux) == 3
    assert_zero_ulp(with_aux[0], selected, label="selected with aux")

    # Chunk size and batch size do not reach a row's bits.
    rechunked = ops.chunked_selected_lm_head(
        h, w, labels, calculate_entropy=True, calculate_sum_pi_squared=True, chunk_size=257, **common
    )
    solo = ops.chunked_selected_lm_head(
        h[7:8], w, labels[7:8], calculate_entropy=True, calculate_sum_pi_squared=True,
        temperatures=None if temps is None else temps[7:8], vocabulary_mask=mask,
    )
    for index, name in enumerate(("selected", "entropy", "sum_pi_squared")):
        assert_zero_ulp(rechunked[index], with_aux[index], label=f"{name} chunk invariance")
        assert_zero_ulp(solo[index], with_aux[index][7:8], label=f"{name} bs=1")

    # A single requested metric keeps its position and its bits.
    selected_e, entropy_only = ops.chunked_selected_lm_head(
        h, w, labels, calculate_entropy=True, **common
    )
    selected_q, squares_only = ops.chunked_selected_lm_head(
        h, w, labels, calculate_sum_pi_squared=True, **common
    )
    assert_zero_ulp(selected_e, selected)
    assert_zero_ulp(selected_q, selected)
    assert_zero_ulp(entropy_only, with_aux[1])
    assert_zero_ulp(squares_only, with_aux[2])

    logits = ops.bf16_linear(h, w).float().masked_fill(mask, float("-inf"))
    want_entropy, want_squares = _fp64_metrics(logits, temps)
    assert float((with_aux[1].double() - want_entropy).abs().max()) < _ENTROPY_ABS_TOL
    assert float(((with_aux[2].double() - want_squares).abs() / want_squares).max()) < _SUM_PI_SQUARED_REL_TOL

    # Gate 2 for the joint backward, against FP64 autograd on the same BF16 logits.
    n = min(rows, 300)
    hg = h[:n].clone().requires_grad_(True)
    wg = w.float().requires_grad_(True)
    sub_labels = labels[:n]
    sub_temps = None if temps is None else temps[:n]
    lp, entropy, squares = ops.chunked_selected_lm_head(
        hg, wg, sub_labels, temperatures=sub_temps, chunk_size=128,
        calculate_entropy=True, calculate_sum_pi_squared=True,
    )
    valid = sub_labels >= 0
    loss = torch.where(valid, lp, 0.0).sum() * 0.7 + entropy.sum() * 0.3 - squares.sum() * 0.5
    dh, dw = torch.autograd.grad(loss, (hg, wg))
    x = hg.detach().double().requires_grad_(True)
    weight = wg.detach().bfloat16().double().requires_grad_(True)
    z = x @ weight.t()
    z = z + (ops.bf16_linear(hg.detach(), wg.detach().bfloat16()).double() - z).detach()
    if sub_temps is not None:
        z = z / sub_temps.double()[:, None]
    logp = torch.log_softmax(z, dim=-1)
    prob = logp.exp()
    reference = (
        torch.where(valid, logp.gather(1, sub_labels.clamp(min=0)[:, None])[:, 0], 0.0).sum() * 0.7
        + (-(prob * logp).sum(-1)).sum() * 0.3
        - (prob * prob).sum() * 0.5
    )
    want_dh, want_dw = torch.autograd.grad(reference, (x, weight))
    assert dh.dtype is torch.bfloat16 and dw.dtype is torch.float32
    assert cosine_f64(dh, want_dh) >= _GATE2_COS
    assert cosine_f64(dw, want_dw) >= _GATE2_COS
