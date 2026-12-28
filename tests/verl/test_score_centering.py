# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit & integration tests for Arm 4: Score Centering (``native_veomni_sc``)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
import importlib.util
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from invariant_kernel.integrations.verl.score_centering import (
    DEFAULT_SCORE_CENTERING_TOPK,
    align_response_topk_tensors,
    chunked_linear_score_centering,
    compute_policy_loss_score_centering,
    compute_score_centering_term_from_logits,
    compute_score_centering_weights,
    extract_vllm_output_topk_logprobs,
    get_score_centering_topk,
    install_score_centering_verl_hooks,
    pack_response_topk_to_rmpad,
    score_centering_loss_from_logits,
)
from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe
from entry.rl.validate import (
    KNOWN_ARMS,
    validate_arm_isolation,
    validate_rl_config,
    validate_verl_schema,
)


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Properties (Marek & Ryabinin 2026-09, arXiv:2609.20807)
# ---------------------------------------------------------------------------


class TestScoreCenteringMath:
    def test_zero_mean_expected_gradient_under_sampler_full_vocab(self) -> None:
        """E_{y ~ q}[grad_z L_SC(y)] == 0 for arbitrary p != q and constant advantage A."""
        torch.manual_seed(0)
        vocab = 19
        z_train = torch.randn(vocab, dtype=torch.float32)
        z_roll = z_train + 0.8 * torch.randn(vocab, dtype=torch.float32)
        log_q = F.log_softmax(z_roll, dim=-1)
        q = log_q.exp()
        adv = torch.tensor([2.5])
        mask = torch.tensor([1.0])

        expected_sc_grad = torch.zeros(vocab)
        expected_pg_grad = torch.zeros(vocab)
        for v in range(vocab):
            z = z_train.unsqueeze(0).clone().requires_grad_(True)
            loss_sc, _ = score_centering_loss_from_logits(
                z,
                sampled_token_ids=torch.tensor([v]),
                rollout_token_log_probs=log_q[v].unsqueeze(0),
                advantages=adv,
                response_mask=mask,
                rollout_full_log_probs=log_q.unsqueeze(0),
            )
            (grad_sc,) = torch.autograd.grad(loss_sc, z)
            expected_sc_grad += q[v] * grad_sc.squeeze(0)

            z2 = z_train.unsqueeze(0).clone().requires_grad_(True)
            log_p = F.log_softmax(z2, dim=-1)
            loss_pg = -(adv * log_p[0, v]).mean()
            (grad_pg,) = torch.autograd.grad(loss_pg, z2)
            expected_pg_grad += q[v] * grad_pg.squeeze(0)

        # Uncentered PG exhibits large systematic drift -A * (q - p).
        assert expected_pg_grad.abs().max().item() > 0.05
        # Score Centering cancels drift identically.
        assert torch.allclose(expected_sc_grad, torch.zeros_like(expected_sc_grad), atol=1e-6)

    def test_zero_mean_expected_gradient_under_modeled_tail_topk(self) -> None:
        """Top-K head + modeled tail yields exact grad = -A(e_y - q_hat) and zero drift under q_hat."""
        torch.manual_seed(1)
        vocab = 24
        k = 6
        z_train = torch.randn(vocab, dtype=torch.float32)
        z_roll = z_train + 0.7 * torch.randn(vocab, dtype=torch.float32)
        log_p = F.log_softmax(z_train, dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(z_roll, dim=-1)
        q = log_q.exp()

        topk_vals, topk_ids = torch.topk(log_q, k=k, dim=-1)
        head_mask = torch.zeros(vocab, dtype=torch.bool)
        head_mask[topk_ids] = True
        q_tail = (1.0 - q[head_mask].sum()).clamp_min(0.0)
        p_tail = (1.0 - p[head_mask].sum()).clamp_min(1e-6)
        rho = q_tail / p_tail
        q_hat = torch.where(head_mask, q, rho * p)
        assert torch.isclose(q_hat.sum(), torch.tensor(1.0), atol=1e-6)

        adv_val = -1.75
        expected_grad = torch.zeros(vocab)
        for v in range(vocab):
            z = z_train.unsqueeze(0).clone().requires_grad_(True)
            loss_sc, _ = score_centering_loss_from_logits(
                z,
                sampled_token_ids=torch.tensor([v]),
                rollout_token_log_probs=torch.log(q_hat[v].clamp_min(1e-12)).unsqueeze(0),
                advantages=torch.tensor([adv_val]),
                response_mask=torch.tensor([1.0]),
                rollout_topk_ids=topk_ids.unsqueeze(0),
                rollout_topk_log_probs=topk_vals.unsqueeze(0),
            )
            (grad_z,) = torch.autograd.grad(loss_sc, z)
            one_hot = F.one_hot(torch.tensor(v), num_classes=vocab).float()
            expected_token_grad = -adv_val * (one_hot - q_hat)
            assert torch.allclose(grad_z.squeeze(0), expected_token_grad, atol=1e-5)
            expected_grad += q_hat[v] * grad_z.squeeze(0)

        assert torch.allclose(expected_grad, torch.zeros_like(expected_grad), atol=1e-6)

    @pytest.mark.parametrize("rollout_is,threshold", [(None, 2.0), ("token", 2.0), ("token", "0.5_2.0")])
    def test_exact_identity_when_rollout_equals_trainer(
        self, rollout_is: str | None, threshold: str | float
    ) -> None:
        """When q == p (on-policy), centering weights vanish and gradients match standard PG."""
        torch.manual_seed(2)
        bsz, seq, vocab, k = 2, 5, 32, 8
        logits = torch.randn(bsz, seq, vocab)
        log_p = F.log_softmax(logits, dim=-1)
        topk_lps, topk_ids = torch.topk(log_p, k=k, dim=-1)
        sampled = torch.randint(0, vocab, (bsz, seq))
        sampled_lp = torch.gather(log_p, -1, sampled.unsqueeze(-1)).squeeze(-1)
        adv = torch.randn(bsz, seq)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.float32)

        c_k, rho, _, _ = compute_score_centering_weights(
            topk_lps,
            topk_lps,
            valid_mask=mask.bool(),
            rollout_is=rollout_is,
            rollout_is_threshold=threshold,
        )
        assert torch.allclose(c_k, torch.zeros_like(c_k), atol=1e-6)
        assert torch.allclose(rho[mask.bool()], torch.ones_like(rho[mask.bool()]), atol=1e-5)

        z_sc = logits.clone().requires_grad_(True)
        loss_sc, _ = score_centering_loss_from_logits(
            z_sc,
            sampled_token_ids=sampled,
            rollout_token_log_probs=sampled_lp,
            advantages=adv,
            response_mask=mask,
            rollout_topk_ids=topk_ids,
            rollout_topk_log_probs=topk_lps,
            rollout_is=rollout_is,
            rollout_is_threshold=threshold,
        )
        (grad_sc,) = torch.autograd.grad(loss_sc, z_sc)

        z_pg = logits.clone().requires_grad_(True)
        lp_pg = torch.gather(F.log_softmax(z_pg, dim=-1), -1, sampled.unsqueeze(-1)).squeeze(-1)
        loss_pg = (-(adv * lp_pg) * mask).sum() / mask.sum()
        (grad_pg,) = torch.autograd.grad(loss_pg, z_pg)

        assert torch.allclose(grad_sc, grad_pg, atol=1e-6)

    def test_invariance_under_constant_logit_shift(self) -> None:
        """Shifting logits z -> z + c leaves both scalar loss and dL/dz invariant, and sum_v dL/dz_v == 0."""
        torch.manual_seed(3)
        bsz, seq, vocab, k = 2, 6, 40, 10
        logits = torch.randn(bsz, seq, vocab)
        roll_logits = logits + 0.5 * torch.randn_like(logits)
        log_q = F.log_softmax(roll_logits, dim=-1)
        topk_lps, topk_ids = torch.topk(log_q, k=k, dim=-1)
        sampled = torch.randint(0, vocab, (bsz, seq))
        sampled_q_lp = torch.gather(log_q, -1, sampled.unsqueeze(-1)).squeeze(-1)
        adv = torch.randn(bsz, seq)
        mask = torch.ones(bsz, seq)

        shift = torch.tensor([[[17.5], [-42.0], [3.25], [0.0], [100.0], [-9.5]]]).expand(bsz, seq, 1)

        z1 = logits.clone().requires_grad_(True)
        loss1, _ = score_centering_loss_from_logits(
            z1, sampled, sampled_q_lp, adv, mask, rollout_topk_ids=topk_ids, rollout_topk_log_probs=topk_lps
        )
        (g1,) = torch.autograd.grad(loss1, z1)

        z2 = (logits + shift).clone().requires_grad_(True)
        loss2, _ = score_centering_loss_from_logits(
            z2, sampled, sampled_q_lp, adv, mask, rollout_topk_ids=topk_ids, rollout_topk_log_probs=topk_lps
        )
        (g2,) = torch.autograd.grad(loss2, z2)

        assert torch.allclose(loss1, loss2, atol=1e-5)
        assert torch.allclose(g1, g2, atol=1e-5)
        # Softmax shift invariance implies logit gradients sum to 0 over vocabulary.
        assert torch.allclose(g1.sum(dim=-1), torch.zeros(bsz, seq), atol=1e-5)

    def test_masked_padding_tokens_excluded_and_all_zero_mask_safe(self) -> None:
        """Masked tokens produce exact 0 grad even with giant advantages and -inf top-K logprobs."""
        torch.manual_seed(4)
        bsz, seq, vocab, k = 2, 5, 20, 6
        logits = torch.randn(bsz, seq, vocab, requires_grad=True)
        roll_lp = F.log_softmax(torch.randn(bsz, seq, vocab), dim=-1)
        topk_lps, topk_ids = torch.topk(roll_lp, k=k, dim=-1)
        sampled = torch.randint(0, vocab, (bsz, seq))
        sampled_lp = torch.gather(roll_lp, -1, sampled.unsqueeze(-1)).squeeze(-1)
        adv = torch.randn(bsz, seq)
        mask = torch.tensor([[1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.float32)

        # Poison masked slots with extreme values and -inf top-k entries.
        adv_poisoned = adv.clone()
        adv_poisoned[~mask.bool()] = 1e6
        topk_lps_poisoned = topk_lps.clone()
        topk_lps_poisoned[~mask.bool()] = float("-inf")

        loss, _ = score_centering_loss_from_logits(
            logits,
            sampled,
            sampled_lp,
            adv_poisoned,
            mask,
            rollout_topk_ids=topk_ids,
            rollout_topk_log_probs=topk_lps_poisoned,
        )
        assert torch.isfinite(loss)
        (grad,) = torch.autograd.grad(loss, logits)
        assert torch.isfinite(grad).all()
        assert torch.equal(grad[~mask.bool()], torch.zeros_like(grad[~mask.bool()]))
        assert grad[mask.bool()].abs().max().item() > 0.0

        # All-zero mask must remain finite with exact zero gradient.
        z_zero = torch.randn(bsz, seq, vocab, requires_grad=True)
        zero_mask = torch.zeros_like(mask)
        loss_zero, _ = score_centering_loss_from_logits(
            z_zero,
            sampled,
            sampled_lp,
            adv_poisoned,
            zero_mask,
            rollout_topk_ids=topk_ids,
            rollout_topk_log_probs=topk_lps_poisoned,
        )
        assert torch.isfinite(loss_zero) and loss_zero.item() == 0.0
        (grad_zero,) = torch.autograd.grad(loss_zero, z_zero)
        assert torch.equal(grad_zero, torch.zeros_like(grad_zero))

    @pytest.mark.parametrize("rollout_is,threshold", [(None, 2.0), ("token", 2.0), ("token", "0.5_2.0")])
    def test_topk_equals_full_vocab_when_k_equals_vocab_and_zero_drift(
        self, rollout_is: str | None, threshold: str | float
    ) -> None:
        """When K == V (rho == 0), Top-K mode matches full-vocab mode (no 0*inf NaN) and cancels drift."""
        torch.manual_seed(5)
        vocab = 14
        z_train = torch.randn(vocab)
        z_roll = z_train + 0.9 * torch.randn(vocab)
        log_q = F.log_softmax(z_roll, dim=-1)
        q = log_q.exp()
        topk_lps, topk_ids = torch.topk(log_q, k=vocab, dim=-1)
        adv = torch.tensor([1.5])
        mask = torch.tensor([1.0])

        exp_grad = torch.zeros(vocab)
        for v in range(vocab):
            z1 = z_train.unsqueeze(0).clone().requires_grad_(True)
            loss_full, _ = score_centering_loss_from_logits(
                z1,
                torch.tensor([v]),
                log_q[v].unsqueeze(0),
                adv,
                mask,
                rollout_full_log_probs=log_q.unsqueeze(0),
                rollout_is=rollout_is,
                rollout_is_threshold=threshold,
            )
            (g_full,) = torch.autograd.grad(loss_full, z1)

            z2 = z_train.unsqueeze(0).clone().requires_grad_(True)
            loss_tk, _ = score_centering_loss_from_logits(
                z2,
                torch.tensor([v]),
                log_q[v].unsqueeze(0),
                adv,
                mask,
                rollout_topk_ids=topk_ids.unsqueeze(0),
                rollout_topk_log_probs=topk_lps.unsqueeze(0),
                rollout_is=rollout_is,
                rollout_is_threshold=threshold,
            )
            (g_tk,) = torch.autograd.grad(loss_tk, z2)

            assert torch.isfinite(loss_tk) and torch.isfinite(g_tk).all()
            assert torch.allclose(loss_full, loss_tk, atol=1e-5)
            assert torch.allclose(g_full, g_tk, atol=1e-5)
            exp_grad += q[v] * g_tk.squeeze(0)

        assert torch.allclose(exp_grad, torch.zeros_like(exp_grad), atol=1e-5)

    @pytest.mark.parametrize("rollout_is,threshold", [(None, 2.0), ("token", 2.0), ("token", "0.5_2.0")])
    def test_topk_fp32_ulp_rounding_dust_does_not_amplify_rho(
        self, rollout_is: str | None, threshold: str | float
    ) -> None:
        """1-2 FP32 ULPs below 1.0 in exp(log_q).sum() must yield exact rho == 0.0, not ~0.12 via /eps."""
        p_probs = torch.tensor([0.5, 0.25, 0.1875, 0.0625], dtype=torch.float32)
        q_probs = torch.tensor([0.125, 0.375, 0.0625, 0.4375 - 2.0**-23], dtype=torch.float32)
        z_train = torch.log(p_probs)
        log_p = F.log_softmax(z_train, dim=-1)
        log_q = torch.log(q_probs)

        while float(1.0 - torch.exp(log_q).sum(dtype=torch.float64)) <= 0.0:
            log_q[-1] = torch.nextafter(log_q[-1], torch.tensor(float("-inf"), dtype=torch.float32))
        while float(1.0 - torch.exp(log_q).sum(dtype=torch.float64)) > 2.5e-7:
            log_q[-1] = torch.nextafter(log_q[-1], torch.tensor(float("inf"), dtype=torch.float32))

        assert torch.exp(log_p).sum().item() == 1.0
        q_deficit = 1.0 - float(torch.exp(log_q).sum(dtype=torch.float64))
        assert 5.0e-8 <= q_deficit <= 2.5e-7

        topk_ids = torch.arange(p_probs.numel(), dtype=torch.int64)
        c_k, rho, p_mass, q_mass = compute_score_centering_weights(
            log_p.unsqueeze(0),
            log_q.unsqueeze(0),
            rollout_is=rollout_is,
            rollout_is_threshold=threshold,
        )
        assert c_k.dtype == torch.float32
        assert rho.dtype == torch.float32
        assert p_mass.dtype == torch.float32
        assert q_mass.dtype == torch.float32
        assert rho.item() == 0.0

        adv = torch.tensor([1.5], dtype=torch.float32)
        mask = torch.tensor([1.0], dtype=torch.float32)
        for v in range(p_probs.numel()):
            z1 = z_train.unsqueeze(0).clone().requires_grad_(True)
            loss_full, _ = score_centering_loss_from_logits(
                z1,
                torch.tensor([v]),
                log_q[v].unsqueeze(0),
                adv,
                mask,
                rollout_full_log_probs=log_q.unsqueeze(0),
                rollout_is=rollout_is,
                rollout_is_threshold=threshold,
            )
            (g_full,) = torch.autograd.grad(loss_full, z1)

            z2 = z_train.unsqueeze(0).clone().requires_grad_(True)
            loss_tk, metrics_tk = score_centering_loss_from_logits(
                z2,
                torch.tensor([v]),
                log_q[v].unsqueeze(0),
                adv,
                mask,
                rollout_topk_ids=topk_ids.unsqueeze(0),
                rollout_topk_log_probs=log_q.unsqueeze(0),
                rollout_is=rollout_is,
                rollout_is_threshold=threshold,
            )
            (g_tk,) = torch.autograd.grad(loss_tk, z2)

            assert metrics_tk["rollout_corr/sc_tail_ratio"] == 0.0
            assert torch.allclose(loss_tk, loss_full, atol=1e-6)
            assert torch.allclose(g_tk, g_full, atol=1e-6)

    @pytest.mark.parametrize(
        "rollout_is,threshold,temperature",
        [(None, 2.0, 1.0), (None, 2.0, 0.7), ("token", 2.0, 1.0), ("token", "0.5_2.0", 1.2)],
    )
    def test_chunked_linear_score_centering_exact_grad_parity(
        self, rollout_is: str | None, threshold: str | float, temperature: float
    ) -> None:
        """Fused chunked lm_head forward & backward matches full-logits autograd on dhidden & dweight."""
        torch.manual_seed(6)
        total_t, hidden, vocab, k = 11, 16, 29, 7
        h_init = torch.randn(1, total_t, hidden, dtype=torch.float32)
        w_init = torch.randn(vocab, hidden, dtype=torch.float32) * 0.2
        labels = torch.randint(0, vocab, (1, total_t))
        labels[0, 0] = -100  # ignored slot
        labels[0, 5] = -100

        roll_logits = torch.randn(1, total_t, vocab)
        roll_lp = F.log_softmax(roll_logits, dim=-1)
        topk_lps, topk_ids = torch.topk(roll_lp, k=k, dim=-1)
        has_topk = torch.tensor([[False, False, True, True, True, True, False, True, True, True, False]])
        # Add -inf padding inside one valid row to verify masked-slot parity.
        topk_lps[0, 3, -2:] = float("-inf")
        adv = torch.randn(1, total_t)
        valid_loss_mask = (labels != -100) & has_topk

        # 1. Chunked fused linear autograd Function (chunk_size=3 forces multiple chunks)
        h_c = h_init.clone().requires_grad_(True)
        w_c = w_init.clone().requires_grad_(True)
        lp_c, ent_c, sc_c, rho_c, pm_c, qm_c = chunked_linear_score_centering(
            h_c,
            w_c,
            labels,
            topk_ids.to(torch.int32),
            topk_lps,
            has_topk,
            temperature=temperature,
            chunk_size=3,
            ignore_index=-100,
            rollout_is=rollout_is,
            rollout_is_threshold=threshold,
        )
        # Combine sampled log_prob + sc_term + small entropy coeff to exercise all 3 backward paths.
        loss_c = (-(adv * (lp_c - sc_c)) * valid_loss_mask.float()).sum() / valid_loss_mask.float().sum()
        loss_c = loss_c - 0.05 * (ent_c * valid_loss_mask.float()).sum() / valid_loss_mask.float().sum()
        dh_c, dw_c = torch.autograd.grad(loss_c, (h_c, w_c))

        # 2. Materialized full-logits reference
        h_r = h_init.clone().requires_grad_(True)
        w_r = w_init.clone().requires_grad_(True)
        logits_r = (h_r @ w_r.t()) / temperature
        log_p_r = F.log_softmax(logits_r, dim=-1)
        safe_labels = labels.clamp(min=0)
        lp_r = torch.gather(log_p_r, -1, safe_labels.unsqueeze(-1)).squeeze(-1)
        lp_r = torch.where(labels != -100, lp_r, torch.zeros_like(lp_r))
        probs_r = logits_r.softmax(dim=-1)
        ent_r = torch.logsumexp(logits_r, dim=-1) - (probs_r * logits_r).sum(dim=-1)
        ent_r = torch.where(labels != -100, ent_r, torch.zeros_like(ent_r))
        sc_r, rho_r, pm_r, qm_r = compute_score_centering_term_from_logits(
            logits_r,
            topk_ids,
            topk_lps,
            valid_mask=(labels != -100) & has_topk,
            rollout_is=rollout_is,
            rollout_is_threshold=threshold,
        )
        loss_r = (-(adv * (lp_r - sc_r)) * valid_loss_mask.float()).sum() / valid_loss_mask.float().sum()
        loss_r = loss_r - 0.05 * (ent_r * valid_loss_mask.float()).sum() / valid_loss_mask.float().sum()
        dh_r, dw_r = torch.autograd.grad(loss_r, (h_r, w_r))

        assert torch.allclose(lp_c, lp_r, atol=1e-5)
        assert torch.allclose(ent_c, ent_r, atol=1e-5)
        assert torch.allclose(sc_c, sc_r, atol=1e-5)
        assert torch.allclose(rho_c, rho_r, atol=1e-5)
        assert torch.allclose(pm_c, pm_r, atol=1e-5)
        assert torch.allclose(qm_c, qm_r, atol=1e-5)
        assert torch.allclose(dh_c, dh_r, atol=1e-5)
        assert torch.allclose(dw_c, dw_r, atol=1e-5)

    def test_chunked_linear_mixed_dtype_bf16_hidden_fp32_weight(self) -> None:
        """bf16 hidden_states with fp32 weight (autocast mismatch) runs cleanly without dtype errors."""
        torch.manual_seed(7)
        h = torch.randn(1, 6, 8, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(16, 8, dtype=torch.float32, requires_grad=True)
        labels = torch.randint(0, 16, (1, 6))
        topk_ids = torch.randint(0, 16, (1, 6, 4), dtype=torch.int32)
        topk_lps = F.log_softmax(torch.randn(1, 6, 4), dim=-1) - 0.5
        has_topk = torch.ones(1, 6, dtype=torch.bool)

        lp, _, sc, _, _, _ = chunked_linear_score_centering(
            h, w, labels, topk_ids, topk_lps, has_topk, chunk_size=2
        )
        loss = -(lp - sc).mean()
        dh, dw = torch.autograd.grad(loss, (h, w))
        assert dh.dtype == torch.bfloat16 and torch.isfinite(dh).all()
        assert dw.dtype == torch.float32 and torch.isfinite(dw).all()


# ---------------------------------------------------------------------------
# 2. VeRL V1 / VeOmni / vLLM Pipeline Integration Tests (CPU)
# ---------------------------------------------------------------------------


@dataclass
class _FakeLogprobEntry:
    logprob: float
    rank: int | None = None


class TestVerlScoreCenteringIntegration:
    def test_vllm_topk_extraction_handles_k_plus_1_and_short_vocab(self) -> None:
        # Step 0: K+1 entries (sampled token ranked 9 > K=3 must be excluded from top-K head).
        # Step 1: only 2 entries (< K=3), padded with (0, -inf).
        # Step 2: unranked entries (rank=None) sorted by descending logprob.
        comp = SimpleNamespace(
            logprobs=[
                {
                    10: _FakeLogprobEntry(-0.2, rank=1),
                    20: _FakeLogprobEntry(-1.1, rank=2),
                    30: _FakeLogprobEntry(-2.0, rank=3),
                    99: _FakeLogprobEntry(-8.5, rank=9),
                },
                {
                    5: _FakeLogprobEntry(-0.3, rank=1),
                    7: _FakeLogprobEntry(-1.4, rank=2),
                },
                {
                    4: _FakeLogprobEntry(-1.5, rank=None),
                    8: _FakeLogprobEntry(-0.4, rank=None),
                    2: _FakeLogprobEntry(-2.2, rank=None),
                    1: _FakeLogprobEntry(-3.0, rank=None),
                },
            ]
        )
        ids, lps = extract_vllm_output_topk_logprobs(comp, topk=3)
        assert isinstance(ids, np.ndarray) and ids.dtype == np.int32
        assert isinstance(lps, np.ndarray) and lps.dtype == np.float32
        assert ids.tolist() == [[10, 20, 30], [5, 7, 0], [8, 4, 2]]
        assert lps[0].tolist() == pytest.approx([-0.2, -1.1, -2.0])
        assert lps[1, :2].tolist() == pytest.approx([-0.3, -1.4])
        assert lps[1, 2] == float("-inf")
        assert lps[2].tolist() == pytest.approx([-0.4, -1.5, -2.2])

    def test_align_response_topk_tensors_with_mask_and_truncation(self) -> None:
        raw_ids = [[11, 12], [21, 22], [31, 32], [41, 42]]
        raw_lps = [[-0.2, -1.2], [-0.3, -1.3], [-0.4, -1.4], [-0.5, -1.5]]
        # Response has a leading non-generated token (0), two generated tokens (1, 1), and a tool token (0).
        mask = torch.tensor([0, 1, 1, 0], dtype=torch.int64)
        aligned_ids, aligned_lps = align_response_topk_tensors(raw_ids, raw_lps, mask)
        assert aligned_ids.dtype == torch.int32
        assert aligned_lps.dtype == torch.float32
        assert aligned_ids.shape == (4, 2)
        assert aligned_ids[1].tolist() == [11, 12]
        assert aligned_ids[2].tolist() == [21, 22]
        assert not torch.isfinite(aligned_lps[0]).any()
        assert not torch.isfinite(aligned_lps[3]).any()

        # Read-only NumPy arrays (as deserialized from Ray Plasma) must align cleanly
        # with zero non-writable UserWarnings and exact torch.equal parity.
        ro_ids = np.array(raw_ids, dtype=np.int32)
        ro_lps = np.array(raw_lps, dtype=np.float32)
        ro_ids.setflags(write=False)
        ro_lps.setflags(write=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ro_aligned_ids, ro_aligned_lps = align_response_topk_tensors(ro_ids, ro_lps, mask)
            full_mask = torch.ones(3, dtype=torch.int64)
            ro_trunc_ids, ro_trunc_lps = align_response_topk_tensors(ro_ids, ro_lps, full_mask)
            list_trunc_ids, list_trunc_lps = align_response_topk_tensors(raw_ids, raw_lps, full_mask)
        assert not caught, f"Unexpected warnings for read-only NumPy arrays: {[str(w.message) for w in caught]}"
        assert torch.equal(ro_aligned_ids, aligned_ids)
        assert torch.equal(ro_aligned_lps, aligned_lps)
        assert torch.equal(ro_trunc_ids, list_trunc_ids)
        assert torch.equal(ro_trunc_lps, list_trunc_lps)
        # Returned tensors must own writable memory (not pin Ray Plasma read-only buffers).
        ro_trunc_ids[0, 0] = 999
        assert ro_trunc_ids[0, 0].item() == 999

    def test_vllm_async_server_hook_captures_topk_concurrently(self) -> None:
        if importlib.util.find_spec("verl") is None or importlib.util.find_spec("vllm") is None:
            pytest.skip("verl/vllm not installed")
        from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer
        from vllm.logprobs import FlatLogprobs
        from invariant_kernel.integrations.verl import score_centering as sc_mod

        hooks = install_score_centering_verl_hooks()
        assert hooks["vllm_server_patched"] is True
        assert hooks["vllm_logprobs_processor_patched"] is True
        assert hooks["agent_loop_compute_score_patched"] is True

        seen_logprobs: dict[str, int | None] = {}
        seen_detokenize: dict[str, bool] = {}
        seen_flat_logprobs: dict[str, bool] = {}

        class _FakeQueue:
            def __init__(self, request_id: str, output: Any) -> None:
                self.request_id = request_id
                self._output = output

            def get_nowait(self) -> Any:
                return None

            async def get(self) -> Any:
                await asyncio.sleep(0.01)
                return self._output

            def close(self) -> None:
                pass

        class _FakeEngine:
            model_config = SimpleNamespace(get_vocab_size=lambda: 1000)

            async def add_request(
                self,
                request_id,
                prompt,
                sampling_params,
                lora_request=None,
                priority=0,
                data_parallel_rank=None,
            ):
                del prompt, lora_request, priority, data_parallel_rank
                seen_logprobs[request_id] = sampling_params.logprobs
                seen_detokenize[request_id] = sampling_params.detokenize
                seen_flat_logprobs[request_id] = sampling_params.flat_logprobs
                tok = 10 if request_id == "req-a" else 20
                k = int(sampling_params.logprobs or 0)
                flat = FlatLogprobs()
                if k > 0:
                    head_ids = [tok + i for i in range(k)]
                    head_lps = [-0.5 - 1.0 * i for i in range(k)]
                    tids = np.array([[tok, *head_ids]], dtype=np.int32)
                    lps = np.array([[head_lps[0], *head_lps]], dtype=np.float32)
                else:
                    tids = np.array([[tok]], dtype=np.int32)
                    lps = np.array([[-0.5]], dtype=np.float32)
                flat.append_rows(tids, lps, np.array([1], dtype=np.int64))
                comp = SimpleNamespace(
                    token_ids=[tok],
                    logprobs=flat,
                    routed_experts=None,
                    finish_reason="stop",
                )
                req_out = SimpleNamespace(
                    finished=True,
                    outputs=[comp],
                    num_cached_tokens=0,
                    prompt_logprobs=None,
                    metrics=None,
                )
                return _FakeQueue(request_id, req_out)

        def _make_fake_server(custom_cfg: dict | None):
            srv = object.__new__(vLLMHttpServer)
            srv._disaggregation_role = "null"
            srv._pd_decode_peers = []
            srv.config = SimpleNamespace(
                max_model_len=64,
                prompt_length=32,
                response_length=16,
                full_determinism=False,
                enable_rollout_routing_replay=False,
                external_kv_cache_invalidation="reset",
                data_parallel_size=1,
                mtp=None,
                custom=custom_cfg,
                get=lambda k, d=None: (
                    custom_cfg if k == "custom" else {"repetition_penalty": 1.0, "ignore_eos": False}.get(k, d)
                ),
            )
            srv.model_config = SimpleNamespace(
                lora_rank=0,
                lora={},
                processor=None,
            )
            srv.engine = _FakeEngine()
            srv.global_steps = 1
            srv.replica_rank = 0
            srv._admitting = 0
            srv._submission_paused = False
            srv._rejecting = False
            srv._resume_event = asyncio.Event()
            srv._resume_event.set()
            srv._warned_missing_spec_decode_stats = False
            return srv

        async def _run():
            sc_srv = _make_fake_server({"score_centering": True, "score_centering_topk": 3})
            out_a, out_b, out_stop = await asyncio.gather(
                sc_srv.generate([1, 2, 3], {"logprobs": True, "temperature": 1.0}, "req-a"),
                sc_srv.generate([4, 5, 6], {"logprobs": True, "temperature": 1.0}, "req-b"),
                sc_srv.generate([4, 5, 6], {"logprobs": True, "temperature": 1.0, "stop": ["</stop>"]}, "req-stop"),
            )
            plain_srv = _make_fake_server(None)
            out_plain = await plain_srv.generate([1, 2, 3], {"logprobs": True, "temperature": 1.0}, "req-plain")
            return out_a, out_b, out_stop, out_plain

        out_a, out_b, out_stop, out_plain = asyncio.run(_run())
        assert seen_logprobs == {"req-a": 3, "req-b": 3, "req-stop": 3, "req-plain": 0}
        # VeRL 0.10 disables detokenize for all token-in-token-out requests without stop/bad_words.
        assert seen_detokenize == {"req-a": False, "req-b": False, "req-stop": True, "req-plain": False}
        assert seen_flat_logprobs == {"req-a": True, "req-b": True, "req-stop": True, "req-plain": True}
        assert not sc_mod._ACTIVE_COMPACT_TOPK_REQS
        assert isinstance(out_a.extra_fields["rollout_topk_ids"], np.ndarray)
        assert out_a.extra_fields["rollout_topk_ids"].dtype == np.int32
        assert out_a.extra_fields["rollout_topk_log_probs"].dtype == np.float32
        assert out_a.extra_fields["rollout_topk_ids"].tolist() == [[10, 11, 12]]
        assert out_b.extra_fields["rollout_topk_ids"].tolist() == [[20, 21, 22]]
        assert out_stop.extra_fields["rollout_topk_ids"].tolist() == [[20, 21, 22]]
        assert "response_topk_ids" not in out_a.extra_fields
        assert "response_topk_log_probs" not in out_a.extra_fields
        assert "response_support_complete" not in out_a.extra_fields
        assert "rollout_topk_ids" not in out_plain.extra_fields

    def test_compact_logprobs_processor_exact_parity_with_stock_vllm(self) -> None:
        """Compact NumPy LogprobsProcessor matches stock dict & FlatLogprobs bit-for-bit across edge cases."""
        if importlib.util.find_spec("vllm") is None:
            pytest.skip("vllm not installed")
        from vllm.sampling_params import SamplingParams
        from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
        from vllm.v1.engine.logprobs import LogprobsProcessor
        from vllm.v1.outputs import LogprobsLists

        from invariant_kernel.integrations.verl import score_centering as sc_mod

        hooks = install_score_centering_verl_hooks()
        assert hooks["vllm_logprobs_processor_patched"] is True

        rng = np.random.default_rng(123)
        topk = 16
        # Heterogeneous batch width (20 > topk=16) and multi-step chunks (spec decode + buffer growth).
        batch_k = 20
        total_steps = 600  # Exceeds initial capacity (512) to exercise geometric growth.

        # Build realistic LogprobsLists: col 0 = sampled token (mix of in-topk and out-of-topk),
        # cols 1..batch_k = unique top-K IDs sorted by descending logprob.
        chunks: list[tuple[list[int], LogprobsLists]] = []
        all_sampled_ids: list[int] = []
        pos = 0
        while pos < total_steps:
            step_n = min(3 if pos % 7 == 0 else 1, total_steps - pos)
            # First 4 tokens simulate short vocab (avail < topk), rest use batch_k > topk.
            cols = 6 if pos < 4 else batch_k
            tids = np.empty((step_n, 1 + cols), dtype=np.int32)
            lps = np.empty((step_n, 1 + cols), dtype=np.float32)
            ranks = np.empty((step_n,), dtype=np.int64)
            for j in range(step_n):
                top_ids = rng.choice(5000, size=cols + 1, replace=False).astype(np.int32)
                top_lps = -np.sort(rng.exponential(2.0, size=cols + 1).astype(np.float32))
                tids[j, 1:] = top_ids[:cols]
                lps[j, 1:] = top_lps[:cols]
                if cols >= topk and (pos + j) % 5 == 0:
                    # Sampled token lies outside top-K (rank > cols).
                    tids[j, 0] = top_ids[cols]
                    lps[j, 0] = top_lps[cols]
                    ranks[j] = cols + 50
                else:
                    r_idx = int((pos + j) % cols)
                    tids[j, 0] = top_ids[r_idx]
                    lps[j, 0] = top_lps[r_idx]
                    ranks[j] = r_idx + 1
                all_sampled_ids.append(int(tids[j, 0]))
            chunks.append((all_sampled_ids[pos : pos + step_n], LogprobsLists(tids, lps, ranks)))
            pos += step_n

        def _make_req(req_id: str, ext_id: str, *, flat: bool = False) -> EngineCoreRequest:
            return EngineCoreRequest(
                request_id=req_id,
                prompt_token_ids=[1, 2, 3],
                mm_features=None,
                sampling_params=SamplingParams(logprobs=topk, detokenize=False, flat_logprobs=flat, max_tokens=1024),
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
                external_req_id=ext_id,
            )

        # 1. Stock vLLM dict[int, Logprob] processor (non-SC request -> completely untouched).
        stock_dict_proc = LogprobsProcessor.from_new_request(None, _make_req("r-stock-1", "ext-stock"))
        assert isinstance(stock_dict_proc.logprobs, list)

        # 2. Stock vLLM FlatLogprobs processor.
        stock_flat_proc = LogprobsProcessor.from_new_request(None, _make_req("r-flat-1", "ext-flat", flat=True))

        # 3. Compact NumPy processor (SC request registered in _ACTIVE_COMPACT_TOPK_REQS).
        sc_mod._ACTIVE_COMPACT_TOPK_REQS["ext-sc"] = topk
        try:
            compact_proc = LogprobsProcessor.from_new_request(object(), _make_req("r-sc-1", "ext-sc"))
        finally:
            sc_mod._ACTIVE_COMPACT_TOPK_REQS.pop("ext-sc", None)
        assert isinstance(compact_proc.logprobs, sc_mod._CompactTopKLogprobs)
        # Tokenizer must be cleared so sample logprobs never invoke detokenization.
        assert compact_proc.tokenizer is None

        for step_tids, lp_lists in chunks:
            eco = EngineCoreOutput(request_id="r", new_token_ids=step_tids, new_logprobs=lp_lists)
            stock_dict_proc.update_from_output(eco)
            stock_flat_proc.update_from_output(eco)
            compact_proc.update_from_output(eco)

        # Verify cumulative_logprob parity.
        assert compact_proc.cumulative_logprob == pytest.approx(stock_dict_proc.cumulative_logprob, rel=1e-5, abs=1e-4)

        # Verify vllm_async_server.py line 713 sampled log_probs extraction parity!
        stock_sampled_lps = [lp[all_sampled_ids[i]].logprob for i, lp in enumerate(stock_dict_proc.logprobs)]
        compact_sampled_lps = [lp[all_sampled_ids[i]].logprob for i, lp in enumerate(compact_proc.logprobs)]
        assert compact_sampled_lps == stock_sampled_lps

        # Verify bit-for-bit torch.equal parity on (rollout_topk_ids, rollout_topk_log_probs)
        # across stock dict, FlatLogprobs, and CompactTopKLogprobs!
        dict_ids, dict_lps = extract_vllm_output_topk_logprobs(SimpleNamespace(logprobs=stock_dict_proc.logprobs), topk)
        flat_ids, flat_lps = extract_vllm_output_topk_logprobs(SimpleNamespace(logprobs=stock_flat_proc.logprobs), topk)
        comp_ids, comp_lps = extract_vllm_output_topk_logprobs(SimpleNamespace(logprobs=compact_proc.logprobs), topk)

        assert comp_ids.shape == (total_steps, topk) and comp_ids.dtype == np.int32
        assert comp_lps.shape == (total_steps, topk) and comp_lps.dtype == np.float32
        assert torch.equal(torch.from_numpy(comp_ids), torch.from_numpy(dict_ids))
        assert torch.equal(torch.from_numpy(comp_lps), torch.from_numpy(dict_lps))
        assert torch.equal(torch.from_numpy(flat_ids), torch.from_numpy(dict_ids))
        assert torch.equal(torch.from_numpy(flat_lps), torch.from_numpy(dict_lps))

        # Verify DELTA-mode slicing + extend parity on _CompactTopKLogprobs.
        part_a = compact_proc.logprobs[:250]
        part_b = compact_proc.logprobs[250:]
        part_a.extend(part_b)
        rejoined_ids, rejoined_lps = part_a.to_topk_arrays(topk)
        assert torch.equal(torch.from_numpy(rejoined_ids), torch.from_numpy(comp_ids))
        assert torch.equal(torch.from_numpy(rejoined_lps), torch.from_numpy(comp_lps))
        assert len(compact_proc.logprobs[:0]) == 0

    def test_agent_loop_compute_score_strips_and_restores_topk_payload(self) -> None:
        """RewardLoopWorker RPC must not receive giant rollout_topk_* arrays, and they must be restored."""
        if importlib.util.find_spec("verl") is None:
            pytest.skip("verl not installed")
        from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker

        hooks = install_score_centering_verl_hooks()
        assert hooks["agent_loop_compute_score_patched"] is True

        seen_extra_keys: list[set[str]] = []

        class _FakeRewardHandle:
            class _RemoteMethod:
                async def remote(self, data):
                    for ef in data.non_tensor_batch["tool_extra_fields"]:
                        seen_extra_keys.append(set(ef.keys()))
                    return {"reward_score": 1.0, "reward_extra_info": {"acc": 1.0}}

            compute_score = _RemoteMethod()

        worker = object.__new__(AgentLoopWorker)
        worker.reward_loop_worker_handles = [_FakeRewardHandle()]
        worker._compute_multi_modal_inputs = lambda output, input_ids: {}
        worker._compute_position_ids = lambda input_ids, attention_mask, mmi, mm_kw: torch.arange(
            input_ids.shape[1]
        ).unsqueeze(0)
        worker._get_mm_processor_kwargs = lambda audios: {}

        ids_arr = np.arange(8, dtype=np.int32).reshape(2, 4)
        lps_arr = np.full((2, 4), -0.5, dtype=np.float32)
        ao = AgentLoopOutput(
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            response_mask=[1, 1],
            response_logprobs=[-0.5, -0.5],
            metrics=AgentLoopMetrics(),
            extra_fields={
                "global_steps": 1,
                "rollout_topk_ids": ids_arr,
                "rollout_topk_log_probs": lps_arr,
            },
        )
        asyncio.run(worker._compute_score([ao], kwargs={"uid": "u1"}))
        assert seen_extra_keys == [{"global_steps"}]
        assert ao.extra_fields["rollout_topk_ids"] is ids_arr
        assert ao.extra_fields["rollout_topk_log_probs"] is lps_arr
        assert ao.reward_score == 1.0

    def test_agent_loop_padding_template_and_multimodal_rmpad_pack(self) -> None:
        """Verify AgentLoopOutput -> TransferQueue -> padding template -> 3D mRoPE rmpad scatter."""
        if importlib.util.find_spec("verl") is None:
            pytest.skip("verl not installed")
        from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
        from verl.trainer.ppo import padding_utils
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import no_padding_2_padding

        hooks = install_score_centering_verl_hooks()
        assert hooks["agent_loop_output_patched"] and hooks["padding_template_patched"]

        k = 4
        ao1 = AgentLoopOutput(
            prompt_ids=[1, 2, 3, 4, 5],
            response_ids=[10, 11, 12],
            response_mask=[1, 1, 1],
            response_logprobs=[-0.2, -0.3, -0.4],
            reward_score=1.0,
            metrics=AgentLoopMetrics(),
            extra_fields={
                "rollout_topk_ids": [[10, 1, 2, 3], [11, 2, 3, 4], [12, 3, 4, 5]],
                "rollout_topk_log_probs": [[-0.2, -1.0, -2.0, -3.0]] * 3,
            },
        )
        ao2 = AgentLoopOutput(
            prompt_ids=[6, 7, 8],
            response_ids=[20, 21],
            response_mask=[1, 1],
            response_logprobs=[-0.5, -0.6],
            reward_score=0.0,
            metrics=AgentLoopMetrics(),
            extra_fields={
                "rollout_topk_ids": [[20, 5, 6, 7], [21, 6, 7, 8]],
                "rollout_topk_log_probs": [[-0.5, -1.5, -2.5, -3.5]] * 2,
            },
        )
        d1 = ao1.as_dict()
        d2 = ao2.as_dict()
        assert "rollout_topk_ids" not in d1["extra_fields"]
        assert d1["rollout_topk_ids"].shape == (3, k)
        assert d2["rollout_topk_ids"].shape == (2, k)

        # Synthetic padding template must shrink rollout_topk_* to response_len=1 with -inf logprobs.
        d1_full = dict(d1)
        d1_full["input_ids"] = torch.cat([d1["prompts"], d1["responses"]])
        d1_full["position_ids"] = torch.arange(len(d1_full["input_ids"])).unsqueeze(0).repeat(4, 1)
        pad_sample, pad_tag = padding_utils.construct_minimal_padding_template(
            d1_full, {"is_padding": False}, eos_token_id=0
        )
        assert pad_tag["is_padding"] is True
        assert pad_sample["rollout_topk_ids"].shape == (1, k)
        assert not torch.isfinite(pad_sample["rollout_topk_log_probs"]).any()

        # Pack multimodal batch (3D mRoPE position_ids) into causal rmpad layout with pad_size=3.
        d2_full = dict(d2)
        d2_full["input_ids"] = torch.cat([d2["prompts"], d2["responses"]])
        d2_full["position_ids"] = torch.arange(len(d2_full["input_ids"])).unsqueeze(0).repeat(4, 1)
        td = tu.list_of_dict_to_tensordict([d1_full, d2_full])
        packed_ids, packed_lps, packed_has = pack_response_topk_to_rmpad(td, pad_size=3, use_ulysses_sp=False)
        total_nnz = len(d1_full["input_ids"]) + len(d2_full["input_ids"])  # 8 + 5 = 13
        assert packed_ids.shape == (total_nnz + 3, k)
        assert not packed_has[-3:].any()

        # Verify causal left-shift alignment matches verl's no_padding_2_padding exactly!
        marker = torch.nested.nested_tensor_from_jagged(
            packed_ids[:total_nnz, 0].float(), td["input_ids"].offsets()
        )
        unpacked = no_padding_2_padding(marker, td)
        assert unpacked[0].tolist() == [10.0, 11.0, 12.0]
        assert unpacked[1].tolist() == [20.0, 21.0, 0.0]

    def test_verl_policy_loss_registration_and_ppo_loss_integration(self) -> None:
        """Registered 'score_centering' policy loss executes inside VeRL ppo_loss with exact grads."""
        if importlib.util.find_spec("verl") is None:
            pytest.skip("verl not installed")
        from tensordict import TensorDict
        from verl.trainer.config.algorithm import RolloutCorrectionConfig
        from verl.trainer.ppo.core_algos import get_policy_loss_fn
        from verl.utils import tensordict_utils as tu
        from verl.workers.config.actor import PolicyLossConfig, VeOmniActorConfig
        from verl.workers.utils import losses as verl_losses

        hooks = install_score_centering_verl_hooks()
        assert hooks["policy_loss_registered"] and hooks["ppo_loss_patched"]
        assert get_policy_loss_fn("score_centering") is compute_policy_loss_score_centering

        torch.manual_seed(8)
        vocab, k = 16, 4
        # Two samples: (P=3, R=3) and (P=2, R=2) -> total_nnz = 10
        prompts = torch.nested.as_nested_tensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])], layout=torch.jagged)
        responses = torch.nested.as_nested_tensor([torch.tensor([6, 7, 8]), torch.tensor([9, 10])], layout=torch.jagged)
        input_ids = torch.nested.as_nested_tensor(
            [torch.tensor([1, 2, 3, 6, 7, 8]), torch.tensor([4, 5, 9, 10])], layout=torch.jagged
        )
        cu = input_ids.offsets()
        response_mask = torch.nested.as_nested_tensor(
            [torch.tensor([1, 1, 1]), torch.tensor([1, 1])], layout=torch.jagged
        )
        old_lp = torch.nested.as_nested_tensor(
            [torch.tensor([-0.4, -0.5, -0.6]), torch.tensor([-0.7, -0.8])], layout=torch.jagged
        )
        adv = torch.nested.as_nested_tensor(
            [torch.tensor([1.0, 1.0, 1.0]), torch.tensor([-1.0, -1.0])], layout=torch.jagged
        )

        logits = torch.randn(10, vocab, requires_grad=True)
        log_p_full = F.log_softmax(logits, dim=-1)
        rolled = torch.roll(input_ids.values(), shifts=-1, dims=0)
        lp_flat = torch.gather(log_p_full, -1, rolled.unsqueeze(-1)).squeeze(-1)

        roll_logits = torch.randn(10, vocab)
        roll_lp_full = F.log_softmax(roll_logits, dim=-1)
        topk_lps, topk_ids = torch.topk(roll_lp_full, k=k, dim=-1)
        sc_flat, rho_flat, pm_flat, qm_flat = compute_score_centering_term_from_logits(
            logits, topk_ids, topk_lps
        )

        model_output = {
            "log_probs": torch.nested.nested_tensor_from_jagged(lp_flat, cu),
            "sc_correction": torch.nested.nested_tensor_from_jagged(sc_flat, cu),
            "sc_tail_ratio": torch.nested.nested_tensor_from_jagged(rho_flat, cu),
            "sc_head_mass_p": torch.nested.nested_tensor_from_jagged(pm_flat, cu),
            "sc_head_mass_q": torch.nested.nested_tensor_from_jagged(qm_flat, cu),
        }
        td = TensorDict(
            {
                "prompts": prompts,
                "responses": responses,
                "input_ids": input_ids,
                "response_mask": response_mask,
                "old_log_probs": old_lp,
                "advantages": adv,
            },
            batch_size=[2],
        )
        tu.assign_non_tensor(td, dp_size=1, batch_num_tokens=5, global_batch_size=2)

        actor_cfg = VeOmniActorConfig(
            strategy="veomni",
            rollout_n=2,
            use_dynamic_bsz=True,
            use_kl_loss=False,
            policy_loss=PolicyLossConfig(
                loss_mode="score_centering",
                rollout_correction=RolloutCorrectionConfig(
                    bypass_mode=True,
                    rollout_is=None,
                    loss_type="reinforce",
                ),
            ),
        )

        loss, metrics = verl_losses.ppo_loss(actor_cfg, model_output, td)
        assert torch.isfinite(loss)
        (grad,) = torch.autograd.grad(loss, logits)
        assert torch.isfinite(grad).all() and grad.abs().max().item() > 0.0
        for key in (
            "actor/pg_loss",
            "actor/ppo_kl",
            "rollout_corr/kl",
            "rollout_corr/sc_correction_abs_mean",
            "rollout_corr/sc_tail_ratio",
            "rollout_corr/sc_head_mass_p",
            "rollout_corr/sc_head_mass_q",
        ):
            assert key in metrics, f"Missing expected metric {key!r}: {sorted(metrics)}"

        # Missing sc_correction must fail loudly rather than silently dropping score centering.
        with pytest.raises(RuntimeError, match="requires 'sc_correction'"):
            verl_losses.ppo_loss(actor_cfg, {"log_probs": model_output["log_probs"]}, td)

    @pytest.mark.parametrize("use_remove_padding", [True, False])
    @pytest.mark.parametrize("use_fused_kernels", [True, False])
    def test_engine_forward_step_e2e_fused_and_eager_parity(
        self,
        use_remove_padding: bool,
        use_fused_kernels: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Full FSDPEngineWithLMHead.forward_step -> VeOmni ForCausalLMLoss -> ppo_loss -> backward."""
        if importlib.util.find_spec("verl") is None or importlib.util.find_spec("veomni") is None:
            pytest.skip("verl/veomni not installed")
        import cloudpickle
        from tensordict import TensorDict
        from veomni.models.loss_utils.cross_entropy_loss import ForCausalLMLoss
        from verl.trainer.config.algorithm import RolloutCorrectionConfig
        from verl.utils import tensordict_utils as tu
        from verl.workers.config.actor import PolicyLossConfig, VeOmniActorConfig
        from verl.workers.engine.fsdp import transformer_impl as fsdp_ti
        from verl.workers.utils import losses as verl_losses

        hooks = install_score_centering_verl_hooks()
        assert hooks["veomni_chunk_logprobs_patched"] and hooks["engine_lm_head_patched"]

        # Keep forward_step purely on CPU (0 GPU usage).
        monkeypatch.setattr(fsdp_ti, "get_device_id", lambda: "cpu")
        monkeypatch.setattr(fsdp_ti, "get_device_name", lambda: "cpu")

        torch.manual_seed(11)
        vocab, hidden, k = 24, 12, 5
        embed_w = torch.randn(vocab, hidden) * 0.3
        lm_head_w = torch.randn(vocab, hidden) * 0.2

        # Build two multimodal-style samples (4D mRoPE position_ids + 2D rollout_topk_*)
        # and verify cloudpickle + maybe_fix_3d_position_ids round-trip before forward_step.
        p1, r1 = torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6, 7])
        p2, r2 = torch.tensor([8, 9]), torch.tensor([10, 11])
        roll_lp1 = F.log_softmax(torch.randn(3, vocab), dim=-1)
        roll_lp2 = F.log_softmax(torch.randn(2, vocab), dim=-1)
        tk_lp1, tk_id1 = torch.topk(roll_lp1, k=k, dim=-1)
        tk_lp2, tk_id2 = torch.topk(roll_lp2, k=k, dim=-1)
        sample_rows = [
            {
                "prompts": p1,
                "responses": r1,
                "input_ids": torch.cat([p1, r1]),
                "position_ids": torch.arange(7).unsqueeze(0).repeat(4, 1),
                "response_mask": torch.tensor([1, 1, 1]),
                "loss_mask": torch.tensor([1, 1, 1]),
                "old_log_probs": torch.gather(roll_lp1, -1, r1.unsqueeze(-1)).squeeze(-1),
                "advantages": torch.tensor([1.25, 1.25, 1.25]),
                "rollout_topk_ids": tk_id1.to(torch.int32),
                "rollout_topk_log_probs": tk_lp1.to(torch.float32),
            },
            {
                "prompts": p2,
                "responses": r2,
                "input_ids": torch.cat([p2, r2]),
                "position_ids": torch.arange(4).unsqueeze(0).repeat(4, 1),
                "response_mask": torch.tensor([1, 1]),
                "loss_mask": torch.tensor([1, 1]),
                "old_log_probs": torch.gather(roll_lp2, -1, r2.unsqueeze(-1)).squeeze(-1),
                "advantages": torch.tensor([-0.75, -0.75]),
                "rollout_topk_ids": tk_id2.to(torch.int32),
                "rollout_topk_log_probs": tk_lp2.to(torch.float32),
            },
        ]
        td: TensorDict = cloudpickle.loads(cloudpickle.dumps(tu.list_of_dict_to_tensordict(sample_rows)))
        tu.maybe_fix_3d_position_ids(td)
        tu.assign_non_tensor(
            td,
            temperature=0.8,
            use_remove_padding=use_remove_padding,
            use_fused_kernels=use_fused_kernels,
            calculate_entropy=False,
            dp_size=1,
            batch_num_tokens=5,
            global_batch_size=2,
        )

        class _TinyVeOmniModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = torch.nn.Parameter(embed_w.clone())
                self.lm_head = torch.nn.Parameter(lm_head_w.clone())

            def forward(
                self,
                input_ids,
                position_ids=None,
                attention_mask=None,
                shift_labels=None,
                temperature=1.0,
                return_dict=True,
                use_cache=False,
            ):
                del position_ids, attention_mask, return_dict, use_cache
                h = F.embedding(input_ids, self.embed)
                if use_fused_kernels:
                    _, _, aux = ForCausalLMLoss(
                        hidden_states=h,
                        weights=self.lm_head,
                        labels=input_ids,
                        shift_labels=shift_labels,
                        return_log_probs=True,
                        temperature=float(temperature),
                        chunk_size=4,
                    )
                    return SimpleNamespace(log_probs=aux.log_probs, entropy=aux.entropy, logits=None)
                logits = h @ self.lm_head.t()
                return SimpleNamespace(logits=logits)

        eng = object.__new__(fsdp_ti.FSDPEngineWithLMHead)
        eng.module = _TinyVeOmniModel()
        eng.model_config = SimpleNamespace(hf_config=None)
        eng.use_ulysses_sp = False
        eng.ulysses_sequence_parallel_size = 1
        eng.pad_to_length = False
        eng.pad_to_length_bucket = 1
        eng._autocast_dtype = torch.float32
        eng.engine_config = SimpleNamespace(
            batch_invariant=False,
            entropy_checkpointing=False,
            entropy_from_logits_with_chunking=False,
            entropy_from_logits_chunk_size=1024,
        )
        eng.get_data_parallel_group = lambda: None

        actor_cfg = VeOmniActorConfig(
            strategy="veomni",
            rollout_n=2,
            use_dynamic_bsz=True,
            use_kl_loss=False,
            policy_loss=PolicyLossConfig(
                loss_mode="score_centering",
                rollout_correction=RolloutCorrectionConfig(
                    bypass_mode=True,
                    rollout_is=None,
                    loss_type="reinforce",
                ),
            ),
        )
        loss_fn = partial(verl_losses.ppo_loss, config=actor_cfg)

        loss, out = eng.forward_step(td, loss_function=loss_fn, forward_only=False)
        loss.backward()

        # Auxiliary SC tensors must be stripped from detached model_output to avoid mini-batch memory growth.
        for sc_key in ("sc_correction", "sc_tail_ratio", "sc_head_mass_p", "sc_head_mass_q"):
            assert sc_key not in out["model_output"]
        assert "rollout_corr/sc_tail_ratio" in out["metrics"]

        # Compare exact gradients against standalone score_centering_loss_from_logits reference.
        ref_embed = embed_w.clone().requires_grad_(True)
        ref_lm = lm_head_w.clone().requires_grad_(True)
        # Response predictors are at indices [3, 4, 5] for sample 0 and [8, 9] for sample 1.
        all_ids = torch.cat([p1, r1, p2, r2])
        all_logits = (F.embedding(all_ids, ref_embed) @ ref_lm.t()) / 0.8
        resp_logits = torch.cat([all_logits[3:6], all_logits[8:10]], dim=0)
        ref_loss, _ = score_centering_loss_from_logits(
            resp_logits,
            sampled_token_ids=torch.cat([r1, r2]),
            rollout_token_log_probs=torch.cat([sample_rows[0]["old_log_probs"], sample_rows[1]["old_log_probs"]]),
            advantages=torch.cat([sample_rows[0]["advantages"], sample_rows[1]["advantages"]]),
            response_mask=torch.ones(5),
            rollout_topk_ids=torch.cat([tk_id1, tk_id2], dim=0),
            rollout_topk_log_probs=torch.cat([tk_lp1, tk_lp2], dim=0),
        )
        d_embed_ref, d_lm_ref = torch.autograd.grad(ref_loss, (ref_embed, ref_lm))

        assert torch.allclose(loss.detach(), ref_loss.detach(), atol=1e-5)
        assert torch.allclose(eng.module.embed.grad, d_embed_ref, atol=1e-5)
        assert torch.allclose(eng.module.lm_head.grad, d_lm_ref, atol=1e-5)

    def test_vllm_cli_accepts_max_logprobs_128(self, monkeypatch: pytest.MonkeyPatch) -> None:
        if importlib.util.find_spec("verl") is None or importlib.util.find_spec("vllm") is None:
            pytest.skip("verl/vllm not installed")
        from verl.workers.rollout.vllm_rollout.utils import build_cli_args_from_config
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.entrypoints.cli.serve import ServeSubcommand
        from vllm.utils.argparse_utils import FlexibleArgumentParser
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        from invariant_kernel.integrations.vllm.qwen3_5 import partial_tail as qwen35_partial_tail

        monkeypatch.setattr(
            MambaManager,
            "_cache_partial_tail_block",
            MambaManager._cache_partial_tail_block,
        )
        monkeypatch.setattr(qwen35_partial_tail, "_installed", qwen35_partial_tail._installed)

        cli = build_cli_args_from_config({"max_logprobs": DEFAULT_SCORE_CENTERING_TOPK})
        parser = FlexibleArgumentParser()
        sub = parser.add_subparsers(dest="subparser")
        ServeSubcommand().subparser_init(sub)
        ns = parser.parse_args(["serve", "/tmp/unused_model_tag"] + cli)
        engine_args = AsyncEngineArgs.from_cli_args(ns)
        assert engine_args.max_logprobs == DEFAULT_SCORE_CENTERING_TOPK

    def test_hot_paths_have_no_chunk_any_sync_or_loop_item_sync(self) -> None:
        """Anti-regression: zero active_sc.any() host syncs in chunk loop; single .tolist() in rmpad pack."""
        import inspect

        from invariant_kernel.integrations.verl import score_centering as sc_mod

        fwd_src = inspect.getsource(sc_mod._ChunkedLinearScoreCentering.forward)
        bwd_src = inspect.getsource(sc_mod._ChunkedLinearScoreCentering.backward)
        pack_src = inspect.getsource(sc_mod.pack_response_topk_to_rmpad)
        assert "active_sc.any()" not in fwd_src
        assert "active_sc.any()" not in bwd_src
        assert ".item()" not in pack_src
        assert ".tolist()" in pack_src


# ---------------------------------------------------------------------------
# 3. Config Resolution, VeRL Schema Validation & Single-Variable Arm Isolation
# ---------------------------------------------------------------------------


class TestNativeVeomniScoreCenteringArmConfig:
    @pytest.mark.parametrize(
        "recipe",
        ["qwen35_dapo", "gemma4_dapo", "qwen38_dapo", "qwen35_geo3k", "gemma4_geo3k", "qwen38_geo3k_8gpu"],
    )
    def test_native_veomni_sc_composes_validates_and_isolates(self, recipe: str) -> None:
        assert "native_veomni_sc" in KNOWN_ARMS
        native = compose_recipe(recipe, arm="native_veomni")
        sc = compose_recipe(recipe, arm="native_veomni_sc")

        assert sc.arm == "native_veomni_sc"
        assert yaml.safe_load(sc.resolved_yaml) == sc.config

        report = validate_rl_config(
            sc.config,
            arm="native_veomni_sc",
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=False,
        )
        assert report["ok"], f"{recipe}:native_veomni_sc validation failed: {report['errors']}"

        if importlib.util.find_spec("verl") is not None and importlib.util.find_spec("omegaconf") is not None:
            schema_errors = validate_verl_schema(sc.config)
            assert not schema_errors, f"{recipe}:native_veomni_sc VeRL schema errors: {schema_errors}"

        isolation = validate_arm_isolation(
            native.config,
            sc.config,
            arm_a="native_veomni",
            arm_b="native_veomni_sc",
        )
        assert isolation["ok"], f"{recipe} native_veomni vs native_veomni_sc violations: {isolation['violations']}"
        assert isolation["diff_count"] > 0

        # Data, reward, trainer, optimizer, VeOmni kernels, and vLLM batch-invariant flags are untouched.
        for identical_section in ("data", "reward", "trainer", "transfer_queue"):
            assert sc.config[identical_section] == native.config[identical_section]
        assert sc.config["actor_rollout_ref"]["actor"]["veomni"] == native.config["actor_rollout_ref"]["actor"]["veomni"]
        assert sc.config["actor_rollout_ref"]["ref"]["veomni"] == native.config["actor_rollout_ref"]["ref"]["veomni"]
        assert sc.config["actor_rollout_ref"]["model"] == native.config["actor_rollout_ref"]["model"]

        env_vars = sc.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert env_vars["VLLM_BATCH_INVARIANT"] == "0"
        assert env_vars["VLLM_PLUGINS"] == ""
        assert "invariant_kernel.integrations.verl.score_centering" in env_vars["VERL_USE_EXTERNAL_MODULES"]
        assert get_score_centering_topk(sc.config["actor_rollout_ref"]["rollout"]) == DEFAULT_SCORE_CENTERING_TOPK
        assert sc.config["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["max_logprobs"] == (
            DEFAULT_SCORE_CENTERING_TOPK
        )
        # Qwen3.8 must preserve recipe/model fsdp_size (8 on *_8gpu recipes, 32 on 4-node recipes).
        if recipe.startswith("qwen38"):
            expected_fsdp = 8 if "_8gpu" in recipe else 32
            assert sc.config["actor_rollout_ref"]["actor"]["veomni"]["fsdp_size"] == expected_fsdp

    def test_native_veomni_sc_discovered_for_ray_cloudpickle_audit(self) -> None:
        from _abi.ray_arms import discover_rl_arms

        arms = discover_rl_arms(CONFIGS_RL_ROOT.parents[1])
        sc_arms = [a for a in arms if a.arm == "native_veomni_sc"]
        assert sc_arms, "Expected native_veomni_sc to be auto-discovered by tests/_abi/ray_arms.py"
        for arm_spec in sc_arms:
            env_map = dict(arm_spec.env_vars)
            assert "invariant_kernel.integrations.verl.score_centering" in env_map["VERL_USE_EXTERNAL_MODULES"]
