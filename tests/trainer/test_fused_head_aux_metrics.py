# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Entropy / sum(p^2) requests stay on the fused SM100 selected-logprob head.

CPU contracts pin the routing of the three chunked-output adapters, including the opt-out
(``fused_aux_metrics=False`` keeps the chunked route); the SM100 tests compare the fused route
with the chunked ``score_chunked_lm_head_rows`` route it replaces.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp
from invariant_kernel.integrations.transformers import _chunked_output_base as co_base
from invariant_kernel.integrations.transformers.deepseek_v41 import chunked_output as dsv41_co
from invariant_kernel.integrations.transformers.glm5 import chunked_output as glm5_co
from invariant_kernel.integrations.transformers.qwen3_5 import chunked_output as q35_co
from invariant_kernel.integrations.transformers.qwen3_8 import chunked_output as q38_co
from invariant_kernel.kernels.common import arch


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _fake_cuda(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_subclass(_FakeCudaTensor)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    num = (actual.detach().double() - expected.detach().double()).norm().item()
    return num / max(expected.detach().double().norm().item(), 1e-12)


# ---------------------------------------------------------------------------
# CPU contracts (default ``pytest --contract``)
# ---------------------------------------------------------------------------
@pytest.mark.trainer
@pytest.mark.contract
def test_fused_scores_are_named_like_the_chunked_route() -> None:
    lp, ent, sq = (torch.zeros(2) for _ in range(3))

    def request(entropy: bool, squares: bool) -> co_base.ScoringRequestBase:
        return co_base.ScoringRequestBase(
            torch.tensor([0, 1]), torch.tensor([0, 1]), None, entropy, squares
        )

    assert list(co_base.fused_scores_to_dict(lp, request(False, False))) == ["log_probs"]
    assert co_base.fused_scores_to_dict((lp, ent), request(True, False)).keys() == {
        "log_probs", "entropy",
    }
    named = co_base.fused_scores_to_dict((lp, sq), request(False, True))
    assert named["sum_pi_squared"] is sq and "entropy" not in named
    assert list(co_base.fused_scores_to_dict((lp, ent, sq), request(True, True))) == [
        "log_probs", "entropy", "sum_pi_squared",
    ]
    with pytest.raises(ValueError):
        co_base.fused_scores_to_dict((lp, ent), request(True, True))
    assert co_base.fused_aux_kwargs(request(False, False)) == {}
    assert co_base.fused_aux_kwargs(request(True, True)) == {
        "calculate_entropy": True,
        "calculate_sum_pi_squared": True,
    }


@pytest.mark.trainer
@pytest.mark.contract
@pytest.mark.parametrize(
    ("module", "vocab", "hidden"),
    [(q35_co, 248320, 2048), (glm5_co, 154880, 6144), (dsv41_co, 129280, 5120)],
    ids=["qwen35", "glm5", "deepseek_v41"],
)
def test_shared_fastpath_keeps_aux_requests_on_the_fused_head_cpu(
    monkeypatch: pytest.MonkeyPatch, module, vocab: int, hidden: int
) -> None:
    monkeypatch.setattr(arch, "is_sm100", lambda _dev=None: True)
    seen: list[dict] = []

    def _fake_fused_head(valid, weight, labels, **kwargs):
        seen.append(kwargs)
        rows = valid.shape[0]
        outputs = [torch.zeros((rows,))]
        outputs += [torch.ones((rows,))] if kwargs.get("calculate_entropy") else []
        outputs += [torch.full((rows,), 2.0)] if kwargs.get("calculate_sum_pi_squared") else []
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def _no_chunked_route(*_args, **_kwargs):
        raise AssertionError("auxiliary metrics fell back to the chunked route")

    monkeypatch.setattr(co_base, "run_fused_selected_head", _fake_fused_head)
    monkeypatch.setattr(co_base, "score_chunked_lm_head_rows", _no_chunked_route)
    hidden_states = _fake_cuda(torch.zeros((1, 2, hidden), dtype=torch.bfloat16))
    weight = _fake_cuda(torch.zeros((vocab, hidden), dtype=torch.bfloat16))
    mask = torch.zeros((vocab,), dtype=torch.bool)

    def score(entropy: bool, squares: bool) -> dict[str, torch.Tensor]:
        request = module.ScoringRequest(
            indices=torch.tensor([0, 1]),
            labels=torch.tensor([2, 5]),
            temperatures=None,
            vocabulary_mask=mask,
            calculate_entropy=entropy,
            calculate_sum_pi_squared=squares,
            temperature_is_one=True,
        )
        return module.score_hidden_rows(hidden_states, weight, request, linear=None)

    assert list(score(False, False)) == ["log_probs"]
    # Selected-only calls keep their old keyword set.
    assert "calculate_entropy" not in seen[-1] and "calculate_sum_pi_squared" not in seen[-1]
    both = score(True, True)
    assert list(both) == ["log_probs", "entropy", "sum_pi_squared"]
    assert float(both["entropy"][0]) == 1.0 and float(both["sum_pi_squared"][0]) == 2.0
    assert seen[-1]["calculate_entropy"] is True and seen[-1]["calculate_sum_pi_squared"] is True
    assert list(score(False, True)) == ["log_probs", "sum_pi_squared"]
    assert "calculate_entropy" not in seen[-1]


@pytest.mark.trainer
@pytest.mark.contract
@pytest.mark.parametrize(
    ("module", "vocab", "hidden"),
    [(q35_co, 248320, 2048), (glm5_co, 154880, 6144), (dsv41_co, 129280, 5120)],
    ids=["qwen35", "glm5", "deepseek_v41"],
)
def test_shared_fastpath_keeps_opted_out_aux_requests_on_the_chunked_route_cpu(
    monkeypatch: pytest.MonkeyPatch, module, vocab: int, hidden: int
) -> None:
    """``fused_aux_metrics=False`` restores the chunked route's definition of the metrics."""
    monkeypatch.setattr(arch, "is_sm100", lambda _dev=None: True)
    routes: list[str] = []

    def _fake_fused_head(valid, weight, labels, **kwargs):
        routes.append("fused")
        assert "calculate_entropy" not in kwargs and "calculate_sum_pi_squared" not in kwargs
        return torch.zeros((valid.shape[0],))

    def _fake_chunked(hidden, weight, request, **_kwargs):
        routes.append("chunked")
        return {"log_probs": torch.zeros((request.labels.numel(),))}

    monkeypatch.setattr(co_base, "run_fused_selected_head", _fake_fused_head)
    monkeypatch.setattr(co_base, "score_chunked_lm_head_rows", _fake_chunked)
    hidden_states = _fake_cuda(torch.zeros((1, 2, hidden), dtype=torch.bfloat16))
    weight = _fake_cuda(torch.zeros((vocab, hidden), dtype=torch.bfloat16))
    mask = torch.zeros((vocab,), dtype=torch.bool)

    def score(entropy: bool, squares: bool) -> None:
        request = module.ScoringRequest(
            indices=torch.tensor([0, 1]),
            labels=torch.tensor([2, 5]),
            temperatures=None,
            vocabulary_mask=mask,
            calculate_entropy=entropy,
            calculate_sum_pi_squared=squares,
            temperature_is_one=True,
            fused_aux_metrics=False,
        )
        module.score_hidden_rows(hidden_states, weight, request, linear=None)

    score(False, False)
    score(True, False)
    score(False, True)
    score(True, True)
    assert routes == ["fused", "chunked", "chunked", "chunked"]


@pytest.mark.trainer
@pytest.mark.contract
def test_fused_head_admits_aux_metrics_unless_opted_out() -> None:
    def request(entropy: bool, squares: bool, fused: bool) -> co_base.ScoringRequestBase:
        return co_base.ScoringRequestBase(
            torch.tensor([0]), torch.tensor([0]), None, entropy, squares, fused_aux_metrics=fused
        )

    assert co_base.fused_head_admits_aux_metrics(request(False, False, False))
    assert not co_base.fused_head_admits_aux_metrics(request(True, False, False))
    assert not co_base.fused_head_admits_aux_metrics(request(False, True, False))
    assert co_base.fused_head_admits_aux_metrics(request(True, True, True))
    # The field goes last, so positional construction keeps its meaning, and is on by default.
    default = co_base.ScoringRequestBase(torch.tensor([0]), torch.tensor([0]), None, True)
    assert default.fused_aux_metrics is True and co_base.fused_head_admits_aux_metrics(default)


@pytest.mark.trainer
@pytest.mark.contract
def test_build_scoring_request_forwards_fused_aux_metrics_for_all_profiles_cpu() -> None:
    """``_build_scoring_request`` forwards ``fused_aux_metrics`` for DeepSeek-V4.1 and Inkling-2."""
    import types
    from invariant_kernel import transformers as ik_tf

    fake_model = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(weight=torch.zeros((32, 8), dtype=torch.bfloat16))
    )
    indices = torch.tensor([0, 1], dtype=torch.long)
    labels = torch.tensor([2, 5], dtype=torch.long)
    for profile in ("qwen35", "qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41"):
        for flag in (True, False):
            req = ik_tf._build_scoring_request(
                profile,
                model=fake_model,
                indices=indices,
                labels=labels,
                temperatures_encoded=None,
                temperature_is_one=True,
                calculate_entropy=True,
                chunk_size=64,
                vocabulary_mask=None,
                fused_aux_metrics=flag,
            )
            assert req.fused_aux_metrics is flag


@pytest.mark.trainer
@pytest.mark.contract
def test_fused_head_aux_backward_short_circuits_when_aux_grads_are_none_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logging-only ``calculate_entropy=True`` (``grad_entropy is None``) short-circuits backward."""
    captured: dict[str, object] = {}

    def _fake_fwd(hidden, w_bf16, labels, **_kwargs):
        rows = hidden.shape[0]
        return (
            torch.zeros((rows,), dtype=torch.float32),
            torch.ones((rows,), dtype=torch.float32),
            torch.full((rows,), 0.5, dtype=torch.float32),
        )

    def _fake_bwd(hidden, w_bf16, labels, grad_selected, **kwargs):
        captured.update(kwargs)
        return torch.zeros_like(hidden), torch.zeros_like(w_bf16, dtype=torch.float32)

    monkeypatch.setattr(co_base, "fused_selected_head_forward", _fake_fwd)
    monkeypatch.setattr(co_base, "fused_selected_head_backward", _fake_bwd)

    hidden = torch.zeros((4, 8), dtype=torch.bfloat16, requires_grad=True)
    weight = torch.zeros((16, 8), dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    spec = co_base.FusedSelectedHeadSpec(
        vocab_size=16,
        hidden_size=8,
        error_prefix="Test",
        max_contiguous_4=True,
        linear_into=lambda h, w, out: out.copy_(h @ w.t()),
    )

    sel, _ent, _sq = co_base._FusedSelectedHeadAux.apply(
        hidden, weight, labels, None, None, 64, spec, True, True
    )
    sel.sum().backward()
    assert captured["entropy"] is None
    assert captured["grad_entropy"] is None
    assert captured["sum_pi_squared"] is None
    assert captured["grad_sum_pi_squared"] is None


@pytest.mark.trainer
@pytest.mark.contract
def test_qwen38_aux_requests_use_the_fused_head_only_at_unit_temperature_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(q38_co, "is_sm100", lambda _dev=None: True)
    routes: list[str] = []

    def _fake_fused(valid, weight, labels, **kwargs):
        routes.append("fused")
        assert kwargs["calculate_entropy"] is True and "temperatures" not in kwargs
        return torch.zeros((valid.shape[0],)), torch.ones((valid.shape[0],))

    def _fake_chunked(hidden, weight, request, **_kwargs):
        routes.append("chunked")
        rows = request.labels.numel()
        return {"log_probs": torch.zeros((rows,)), "entropy": torch.zeros((rows,))}

    monkeypatch.setattr(q38_co, "run_fused_selected_head", _fake_fused)
    monkeypatch.setattr(q38_co, "score_chunked_lm_head_rows", _fake_chunked)
    hidden_states = _fake_cuda(torch.zeros((1, 2, 2560), dtype=torch.bfloat16))
    weight = _fake_cuda(torch.zeros((248320, 2560), dtype=torch.bfloat16))
    mask = torch.zeros((248320,), dtype=torch.bool)

    def score(temperatures, temperature_is_one=None, **switch) -> dict[str, torch.Tensor]:
        request = q38_co.ScoringRequest(
            torch.tensor([0, 1]), torch.tensor([2, 5]), temperatures, mask, True,
            temperature_is_one=temperature_is_one, **switch,
        )
        return q38_co.score_hidden_rows(hidden_states, weight, request, linear=None)

    assert list(score(torch.ones(2), temperature_is_one=True)) == ["log_probs", "entropy"]
    score(None)
    score(1.0)
    score(torch.ones(2))
    assert routes == ["fused"] * 4

    # A greedy row scores its log-prob from the raw logits but reports metrics at the clamped
    # temperature on the chunked route, so it must not move.
    routes.clear()
    score(0.0)
    score(torch.tensor([0.0, 1.0]))
    score(torch.tensor([0.7, 1.0]))
    assert routes == ["chunked"] * 3

    # Opted out, even an all-unit request keeps the chunked route and its metrics: a row's
    # route, and with it its metrics, no longer depends on the other rows' temperatures.
    routes.clear()
    score(torch.ones(2), temperature_is_one=True, fused_aux_metrics=False)
    score(None, fused_aux_metrics=False)
    score(torch.tensor([0.7, 1.0]), fused_aux_metrics=False)
    assert routes == ["chunked"] * 3



@pytest.mark.trainer
@pytest.mark.contract
def test_qwen38_temperature_class_resolves_with_one_host_sync_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = torch.zeros((248320,), dtype=torch.bool)

    def classify(temperatures, temperature_is_one=None) -> int:
        request = q38_co.ScoringRequest(
            torch.tensor([0, 1]), torch.tensor([2, 5]), temperatures, mask, True,
            temperature_is_one=temperature_is_one,
        )
        return q38_co._qwen38_temperature_class(request)

    syncs: list[int] = []
    real_item = torch.Tensor.item

    def counting_item(self):
        syncs.append(1)
        return real_item(self)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    # Hints and Python scalars never touch the device.
    assert classify(torch.tensor([0.7, 0.0]), temperature_is_one=True) == q38_co._TEMPERATURE_UNIT
    assert classify(None) == q38_co._TEMPERATURE_UNIT
    assert classify(1.0) == q38_co._TEMPERATURE_UNIT
    assert classify(0.0) == q38_co._TEMPERATURE_GREEDY
    assert classify(0.7) == q38_co._TEMPERATURE_PROCESSED
    assert classify("unknown") == q38_co._TEMPERATURE_GREEDY
    assert syncs == []
    # A tensor is classified by one reduction, whatever it holds.
    for temperatures, expected in (
        (torch.ones(2), q38_co._TEMPERATURE_UNIT),
        (torch.tensor([0.0, 1.0]), q38_co._TEMPERATURE_GREEDY),
        (torch.tensor([0.0, 0.7]), q38_co._TEMPERATURE_PROCESSED),
        (torch.tensor([1.0, float("nan")]), q38_co._TEMPERATURE_PROCESSED),
    ):
        syncs.clear()
        assert classify(temperatures) == expected
        assert len(syncs) == 1
    monkeypatch.undo()

    # The pre-existing predicate keeps its meaning.
    for temperatures, processed in ((torch.ones(2), False), (0.0, False), (0.85, True)):
        request = q38_co.ScoringRequest(
            torch.tensor([0, 1]), torch.tensor([2, 5]), temperatures, mask, False
        )
        assert q38_co._is_qwen38_temperature_processed(request) is processed


# ---------------------------------------------------------------------------
# SM100 device contracts
# ---------------------------------------------------------------------------
def _chunked_route_kwargs(name: str) -> dict:
    if name == "qwen35":
        from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import (
            _qwen35_entropy_from_logits,
            _qwen35_logprobs_from_logits,
        )

        return dict(
            logprobs_fn=_qwen35_logprobs_from_logits,
            entropy_fn=_qwen35_entropy_from_logits,
            error_prefix="Qwen3.5",
            require_vocabulary_mask=True,
        )
    if name in ("qwen38", "qwen4_35b"):
        from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import (
            _qwen38_logprobs_from_logits,
        )

        return dict(
            logprobs_fn=_qwen38_logprobs_from_logits,
            entropy_fn=q38_co._qwen38_entropy_from_logits,
            error_prefix="Qwen3.8",
            require_vocabulary_mask=True,
            temper_fn=None,
            clamp_temperature_before_logprob=False,
            clamp_aux_temperature=True,
        )
    return dict(
        logprobs_fn=glm5_co._glm5_logprobs_from_logits,
        entropy_fn=glm5_co._glm5_entropy_from_logits,
        error_prefix="GLM-5.3",
        require_vocabulary_mask=True,
    )


_MODELS = {
    "qwen35": (q35_co, 248320, 2048, 1024),
    "qwen38": (q38_co, 248320, 2560, 1024),
    # Qwen4-35B-A3B scores through the Qwen3.8 adapter with its own head width.
    "qwen4_35b": (q38_co, 248320, 2048, 1024),
    "glm5": (glm5_co, 154880, 6144, 2048),
}


@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.gate1
@pytest.mark.gate2
@pytest.mark.parametrize(
    ("name", "temp_mode"),
    [
        ("qwen35", "one"),
        ("qwen35", "mixed"),
        ("qwen38", "one"),
        ("qwen4_35b", "one"),
        pytest.param("glm5", "one", marks=pytest.mark.full),
        ("glm5", "mixed"),
    ],
)
@pytest.mark.parametrize("rows", [17, 1025, pytest.param(4097, marks=pytest.mark.full)])
def test_sm100_fused_head_aux_matches_the_chunked_route(name: str, temp_mode: str, rows: int) -> None:
    require_sm100("fused-head auxiliary metrics require SM100/B200 CUDA")
    module, vocab, hidden, chunk = _MODELS[name]
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(rows + vocab)
    h = (torch.randn((1, rows, hidden), device=device, generator=gen) * 0.5).bfloat16()
    w = (torch.randn((vocab, hidden), device=device, generator=gen) * hidden**-0.5).bfloat16()
    labels = torch.randint(0, vocab - 400, (rows,), device=device, generator=gen)
    if temp_mode == "one":
        temps = torch.ones((rows,), device=device)
    else:
        base = torch.tensor([0.7, 1.0, 1.25, 0.85], device=device)
        temps = base[torch.arange(rows, device=device) % 4].contiguous()
    mask = torch.zeros((vocab,), device=device, dtype=torch.bool)
    mask[vocab - 264 : vocab - 262] = True
    mask[vocab - 243 :] = True
    request = module.ScoringRequest(
        indices=torch.arange(rows, device=device),
        labels=labels,
        temperatures=co_base.fp32_bits(temps),
        vocabulary_mask=mask,
        calculate_entropy=True,
        calculate_sum_pi_squared=True,
        chunk_size=chunk,
    )
    grads = [torch.randn((rows,), device=device, generator=gen) for _ in range(3)]
    names = ("log_probs", "entropy", "sum_pi_squared")

    def run(score):
        hf = h.clone().requires_grad_(True)
        wf = w.clone().requires_grad_(True)
        out = score(hf, wf)
        return out, torch.autograd.grad([out[key] for key in names], (hf, wf), grads)

    fused, fused_grads = run(lambda hf, wf: module.score_hidden_rows(hf, wf, request, linear=None))
    chunked, chunked_grads = run(
        lambda hf, wf: co_base.score_chunked_lm_head_rows(
            hf, wf, request, linear=module._head_linear, **_chunked_route_kwargs(name)
        )
    )
    assert list(fused) == list(names)
    assert_zero_ulp(
        fused["log_probs"].detach(), chunked["log_probs"].detach(),
        label=f"{name} rows={rows} temp={temp_mode} selected log-probs",
    )

    # FP64 metrics of the distribution the log-probability uses, from the provider's logits.
    entropies, squares = [], []
    with torch.no_grad():
        for start in range(0, rows, 256):
            logits = module._head_linear(h[0, start : start + 256], w).float()
            logits = logits.masked_fill(mask, float("-inf")) / temps[start : start + 256, None]
            logp = torch.log_softmax(logits.double(), dim=-1)
            prob = logp.exp()
            entropies.append(-(prob * logp.masked_fill(torch.isneginf(logp), 0.0)).sum(-1))
            squares.append((prob * prob).sum(-1))
    want_entropy, want_squares = torch.cat(entropies), torch.cat(squares)
    assert fused["entropy"].dtype is torch.float32 and fused["sum_pi_squared"].dtype is torch.float32
    assert float((fused["entropy"].double() - want_entropy).abs().max()) < 2e-5
    assert float(((fused["sum_pi_squared"].double() - want_squares).abs() / want_squares).max()) < 1e-5
    # The chunked route computes both metrics in BF16; it agrees only to that precision.
    assert float((fused["entropy"] - chunked["entropy"].float()).abs().max()) < 0.25

    assert fused_grads[0].dtype is torch.bfloat16 and fused_grads[1].dtype is torch.bfloat16
    assert torch.isfinite(fused_grads[0]).all() and torch.isfinite(fused_grads[1]).all()
    assert torch.count_nonzero(fused_grads[1][mask]) == 0
    assert _rel_l2(fused_grads[0], chunked_grads[0]) < 1e-2
    assert _rel_l2(fused_grads[1], chunked_grads[1]) < 1e-2


@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.gate1
@pytest.mark.parametrize("hidden", [2560, 2048], ids=["qwen38", "qwen4_35b"])
def test_sm100_qwen38_fused_head_aux_uses_the_fused_row_max_route(hidden: int) -> None:
    """1024 unmasked rows take the GEMM+row-max epilogue; its metrics equal the scanned route."""
    require_sm100("fused-head auxiliary metrics require SM100/B200 CUDA")
    assert hidden in q38_co._ALLOWED_HEAD_HIDDEN_SIZES
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(38)
    h = (torch.randn((1024, hidden), device=device, generator=gen) * 0.5).bfloat16()
    w = (torch.randn((248320, hidden), device=device, generator=gen) * hidden**-0.5).bfloat16()
    labels = torch.randint(0, 248000, (1024,), device=device, generator=gen)
    spec = q38_co._qwen38_head_spec(hidden)
    assert spec.linear_with_rowmax_into is not None
    selected = co_base.run_fused_selected_head(h, w, labels, spec=spec)
    with_aux = co_base.run_fused_selected_head(
        h, w, labels, spec=spec, calculate_entropy=True, calculate_sum_pi_squared=True
    )
    # 300 rows are below the epilogue's 512-row floor and scan the row max instead.
    scanned = co_base.run_fused_selected_head(
        h[:300], w, labels[:300], spec=spec, calculate_entropy=True, calculate_sum_pi_squared=True
    )
    assert_zero_ulp(with_aux[0], selected, label="q38 selected with aux")
    for index, name in enumerate(("selected", "entropy", "sum_pi_squared")):
        assert_zero_ulp(scanned[index], with_aux[index][:300], label=f"q38 {name} row-max route")


@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.gate1
@pytest.mark.parametrize("tempered", [False, True])
def test_sm100_fused_head_sum_pi_squared_only_keeps_no_tensor_on_the_autograd_node(tempered: bool) -> None:
    """A ``sum(p^2)``-only request saves tensors through ``save_for_backward`` alone."""
    require_sm100("fused-head auxiliary metrics require SM100/B200 CUDA")
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(61)
    rows, vocab, hidden = 300, 248320, 2560
    h = (torch.randn((rows, hidden), generator=gen) * 0.5).bfloat16().to(device)
    w = (torch.randn((vocab, hidden), generator=gen) * hidden**-0.5).bfloat16().to(device)
    labels = torch.randint(0, vocab - 400, (rows,), generator=gen).to(device)
    mask = torch.zeros((vocab,), device=device, dtype=torch.bool)
    mask[vocab - 243 :] = True
    temps = (torch.rand((rows,), generator=gen) + 0.4).to(device) if tempered else None
    g, g_sq = (torch.randn((rows,), generator=gen).to(device) for _ in range(2))
    spec = q38_co._qwen38_head_spec(hidden)

    def grads(*, save_on_cpu=False, **flags):
        hg, wg = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
        hooks = torch.autograd.graph.save_on_cpu() if save_on_cpu else contextlib.nullcontext()
        with hooks:
            out = co_base.run_fused_selected_head(
                hg, wg, labels, spec=spec, temperatures=temps, vocabulary_mask=mask, **flags
            )
        node = out[-1].grad_fn
        assert [name for name, value in vars(node).items() if isinstance(value, torch.Tensor)] == []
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
