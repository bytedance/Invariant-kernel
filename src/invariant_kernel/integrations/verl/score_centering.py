# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Score Centering (Arm 4: ``native_veomni_sc``) for VeRL 0.9.1 + VeOmni + vLLM.

Implements additive **Score Centering** from Marek & Ryabinin (2026-09),
*"Score Centering Stabilizes Off-policy Reinforcement Learning"*
(arXiv:2609.20807), as a strictly single-variable control arm on top of
``native_veomni`` (zero batch-invariant model operators or vLLM plugins).

Exact formulation
-----------------
Let :math:`p_\\theta(v) = \\pi_\\theta(v \\mid s)` be the trainer policy and
:math:`q(v) = \\pi_{\\text{rollout}}(v \\mid s)` be the sampler policy
(detached w.r.t. :math:`\\theta`). For a sampled response token
:math:`y_t \\sim q`, advantage :math:`A_t`, and optional token-level
importance-weight function :math:`f(r)` (with :math:`f(r) = 1` for pure Score
Centering, :math:`f(r) = \\min(r, c)` for TIS, or
:math:`f(r) = r \\cdot \\mathbf{1}[c_{\\text{low}} \\le r \\le c_{\\text{high}}]`
for IcePop):

1. **Full-vocabulary Score Centering** (minimized scalar surrogate):

   .. math::

      \\mathcal{L}_{\\text{SC}, t}
        = -A_t \\left(
            \\operatorname{sg}\\!\\left[f\\!\\left(\\frac{p_\\theta(y_t)}{q(y_t)}\\right)\\right]
            \\log p_\\theta(y_t)
            - \\sum_{v \\in \\mathcal{V}}
              \\operatorname{sg}\\!\\left[q(v)\\,f\\!\\left(\\frac{p_\\theta(v)}{q(v)}\\right)\\right]
              \\log p_\\theta(v)
          \\right).

   For pure Score Centering (:math:`f \\equiv 1`), differentiating w.r.t.
   logits :math:`z_t` yields :math:`\\partial \\mathcal{L}_{\\text{SC}, t} / \\partial z_{t,v} = -A_t(\\delta_{v, y_t} - q(v))`,
   whose expectation under :math:`y_t \\sim q` is identically zero (zero
   training-inference drift), which reduces identically to standard policy
   gradient when :math:`q = p_\\theta`, and is invariant under constant logit
   shifts :math:`z \\mapsto z + c`.

2. **Top-K head + modeled tail approximation** (arXiv:2609.20807 §3.2,
   default :math:`K = 128`, :math:`\\varepsilon = 10^{-6}`):
   Given the sampler's top-:math:`K` support :math:`\\mathcal{H}_t` with
   log-probabilities :math:`\\log q(v)`, the unobserved tail
   :math:`\\mathcal{T}_t = \\mathcal{V} \\setminus \\mathcal{H}_t` is modeled
   as :math:`\\hat{q}(v) = \\rho_t p_\\theta(v)` where

   .. math::

      \\rho_t = \\frac{\\max\\!\\left(1 - \\sum_{v \\in \\mathcal{H}_t} q(v),\\, 0\\right)}
                      {\\max\\!\\left(1 - \\sum_{v \\in \\mathcal{H}_t} p_\\theta(v),\\, \\varepsilon\\right)},
      \\qquad
      \\alpha_t = \\begin{cases}
        0 & \\rho_t = 0, \\\\
        \\rho_t \\, f(1 / \\rho_t) & \\rho_t > 0.
      \\end{cases}

   Using :math:`\\sum_{v \\in \\mathcal{V}} p_\\theta(v) \\nabla_\\theta \\log p_\\theta(v) = 0`,
   the tail contribution folds onto :math:`\\mathcal{H}_t`:

   .. math::

      \\text{sc\\_term}_t
        = \\sum_{v \\in \\mathcal{H}_t}
          \\underbrace{\\operatorname{sg}\\!\\left[
            q(v)\\,f\\!\\left(\\frac{p_\\theta(v)}{q(v)}\\right)
            - \\alpha_t\\,p_\\theta(v)
          \\right]}_{c_{t,v}}
          \\log p_\\theta(v),
      \\qquad
      \\mathcal{L}_{\\text{SC}, t}
        = -A_t \\bigl(w_t \\log p_\\theta(y_t) - \\text{sc\\_term}_t\\bigr).

VeRL 0.9.1 integration
----------------------
Installed ``verl==0.9.1`` does not yet include upstream PR #8010
(``bypass_pg_sc`` / ``topk_log_probs``). Loading this module via
``VERL_USE_EXTERNAL_MODULES`` installs strictly config-gated, idempotent hooks
across the VeRL V1 + VeOmni + vLLM pipeline (100% inert when score centering
is disabled):

1. ``vLLMHttpServer.generate`` captures the sampler's top-:math:`K` token IDs
   and log-probabilities into ``TokenOutput.extra_fields``.
2. ``AgentLoopOutput.as_dict`` and ``construct_minimal_padding_template`` align
   ``rollout_topk_ids`` (``int32``, ``[R, K]``) and ``rollout_topk_log_probs``
   (``float32``, ``[R, K]``) with ``response_mask`` in TransferQueue.
3. ``FSDPEngineWithLMHead`` (inherited by ``VeOmniEngineWithLMHead``) and
   VeOmni's ``chunk_logprobs_function`` stream the fused chunked ``lm_head``
   projection through :class:`_ChunkedLinearScoreCentering` (zero full-vocab
   logits materialization at 131K–262K tokens), with an exact eager-logits
   fallback when ``use_fused_kernels=False``.
4. ``@register_policy_loss("score_centering")`` combines ``log_prob`` and
   ``sc_correction`` inside VeRL's native ``ppo_loss`` (preserving KL loss,
   entropy loss, and global-batch ``agg_loss`` normalization verbatim).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import functools
import logging
import threading
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

DEFAULT_SCORE_CENTERING_TOPK: int = 128
DEFAULT_SCORE_CENTERING_EPS: float = 1e-6
_LOG_RATIO_CLAMP: float = 20.0

_THREAD_LOCAL = threading.local()
# Active request_ids registered for compact NumPy top-K logprob capture inside
# vLLM's in-process LogprobsProcessor (strictly empty when score_centering is off).
_ACTIVE_COMPACT_TOPK_REQS: dict[str, int] = {}


@dataclass
class _EngineSCState:
    """Per-micro-batch score-centering context shared between engine and chunked lm_head."""

    rollout_is: str | None = None
    rollout_is_threshold: str | float = 2.0
    eps: float = DEFAULT_SCORE_CENTERING_EPS
    use_remove_padding: bool = True
    seq_lengths: torch.Tensor | None = None
    padded_seq_len: int = 0
    topk_ids_packed: torch.Tensor | None = None
    topk_log_probs_packed: torch.Tensor | None = None
    has_topk_packed: torch.Tensor | None = None
    result: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    extra_metrics: dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class _LossSCInputs:
    """Per-micro-batch score-centering tensors forwarded from ``ppo_loss`` to policy_loss_fn."""

    sc_correction: torch.Tensor
    aux_metrics: dict[str, torch.Tensor]


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    return default


def get_score_centering_topk(rollout_config: Any) -> int | None:
    """Return configured top-K (> 0) if score centering is enabled on ``rollout_config``, else None."""
    custom = _cfg_get(rollout_config, "custom", None)
    if not custom or not bool(_cfg_get(custom, "score_centering", False)):
        return None
    raw_k = _cfg_get(custom, "score_centering_topk", DEFAULT_SCORE_CENTERING_TOPK)
    topk = int(raw_k)
    if topk < 1:
        raise ValueError(f"rollout.custom.score_centering_topk must be >= 1, got {topk}")
    return topk


def _parse_is_thresholds(threshold_spec: str | float | int | None) -> tuple[float, float | None]:
    """Parse VeRL ``rollout_is_threshold`` into ``(upper, lower_or_none)``.

    Matches ``verl.trainer.ppo.rollout_corr_helper._parse_rollout_is_threshold``:
    - Single float/int/float-string -> TIS upper bound ``(upper, None)``
    - ``"lower_upper"`` string -> IcePop interval ``(upper, lower)``
    """
    if threshold_spec is None:
        return 2.0, None
    if isinstance(threshold_spec, bool):
        raise TypeError("rollout_is_threshold must be a float or string, not bool")
    if isinstance(threshold_spec, (int, float)):
        upper = float(threshold_spec)
        if upper <= 0.0:
            raise ValueError(f"rollout_is_threshold must be > 0, got {upper}")
        return upper, None
    if isinstance(threshold_spec, str):
        parts = [p.strip() for p in threshold_spec.strip().split("_")]
        if len(parts) == 1 and parts[0]:
            upper = float(parts[0])
            if upper <= 0.0:
                raise ValueError(f"rollout_is_threshold must be > 0, got {upper}")
            return upper, None
        if len(parts) == 2 and parts[0] and parts[1]:
            lower = float(parts[0])
            upper = float(parts[1])
            if lower <= 0.0 or upper <= 0.0 or lower > upper:
                raise ValueError(
                    f"Invalid IcePop rollout_is_threshold={threshold_spec!r}: "
                    f"expected 0 < lower <= upper"
                )
            return upper, lower
        raise ValueError(f"Invalid rollout_is_threshold string: {threshold_spec!r}")
    raise TypeError(f"Unsupported rollout_is_threshold type: {type(threshold_spec).__name__}")


# ---------------------------------------------------------------------------
# Pure PyTorch Score Centering math (arXiv:2609.20807)
# ---------------------------------------------------------------------------


def evaluate_is_weight_fn(
    ratios: torch.Tensor,
    *,
    rollout_is: str | None = None,
    rollout_is_threshold: str | float | None = 2.0,
) -> torch.Tensor:
    """Evaluate token-level IS weight function :math:`f(r)` on probability ratios ``ratios``.

    - ``rollout_is=None``: pure Score Centering, :math:`f(r) = 1`.
    - ``rollout_is="token"`` with scalar threshold ``c``: TIS, :math:`f(r) = \\min(r, c)`.
    - ``rollout_is="token"`` with ``"lo_hi"`` threshold: IcePop,
      :math:`f(r) = r \\cdot \\mathbf{1}[\\text{lo} \\le r \\le \\text{hi}]`.
    """
    if rollout_is is None:
        return torch.ones_like(ratios)
    if rollout_is != "token":
        raise ValueError(
            f"Score centering only supports token-local rollout_is in (None, 'token'); got {rollout_is!r}"
        )
    upper, lower = _parse_is_thresholds(rollout_is_threshold)
    if lower is None:
        return ratios.clamp(min=0.0, max=upper)
    in_bounds = (ratios >= lower) & (ratios <= upper)
    return torch.where(in_bounds, ratios, torch.zeros_like(ratios))


@torch.no_grad()
def compute_score_centering_weights(
    trainer_head_log_probs: torch.Tensor,
    rollout_topk_log_probs: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    rollout_is: str | None = None,
    rollout_is_threshold: str | float | None = 2.0,
    eps: float = DEFAULT_SCORE_CENTERING_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute detached Top-K head centering coefficients :math:`c_v = q(v) f(p(v)/q(v)) - \\alpha p(v)`.

    Args:
        trainer_head_log_probs: Trainer log-probabilities gathered at ``rollout_topk_ids``,
            shape ``(..., K)``.
        rollout_topk_log_probs: Sampler top-K log-probabilities, shape ``(..., K)``.
            Non-finite entries (e.g. ``-inf`` padding slots) are masked out cleanly.
        valid_mask: Optional boolean mask of shape ``(...)`` marking active response positions.
        rollout_is: ``None`` for pure Score Centering (:math:`f \\equiv 1`) or ``"token"`` for
            TIS / IcePop composition.
        rollout_is_threshold: Scalar upper bound (TIS) or ``"lower_upper"`` (IcePop).
        eps: Floor on trainer tail mass :math:`p_{\\text{tail}}` (default ``1e-6``).

    Returns:
        ``(c_k, rho, p_head_mass, q_head_mass)`` all detached in ``float32``:
        - ``c_k``: ``(..., K)`` detached per-head coefficients.
        - ``rho``: ``(...)`` tail mass ratio :math:`q_{\\text{tail}} / p_{\\text{tail}}`.
        - ``p_head_mass``: ``(...)`` trainer probability mass on top-K head.
        - ``q_head_mass``: ``(...)`` sampler probability mass on top-K head.
    """
    p_lp = trainer_head_log_probs.detach().float()
    q_lp = rollout_topk_log_probs.detach().float()

    valid_k = torch.isfinite(q_lp) & torch.isfinite(p_lp)
    if valid_mask is not None:
        valid_k = valid_k & valid_mask.to(dtype=torch.bool, device=q_lp.device).unsqueeze(-1)

    safe_p_lp = torch.where(valid_k, p_lp.clamp(max=0.0), torch.zeros_like(p_lp))
    safe_q_lp = torch.where(valid_k, q_lp.clamp(max=0.0), torch.zeros_like(q_lp))

    p_head = torch.where(valid_k, torch.exp(safe_p_lp), torch.zeros_like(safe_p_lp))
    q_head = torch.where(valid_k, torch.exp(safe_q_lp), torch.zeros_like(safe_q_lp))

    p_head_mass = p_head.sum(dim=-1)
    q_head_mass = q_head.sum(dim=-1)

    has_any = valid_k.any(dim=-1)
    q_tail = (1.0 - q_head_mass).clamp_min(0.0)
    p_tail = (1.0 - p_head_mass).clamp_min(float(eps))
    rho = torch.where(has_any, q_tail / p_tail, torch.zeros_like(q_tail))

    if rollout_is is None:
        alpha = rho
        c_k = torch.where(valid_k, q_head - alpha.unsqueeze(-1) * p_head, torch.zeros_like(q_head))
    else:
        log_ratio_head = (safe_p_lp - safe_q_lp).clamp(min=-_LOG_RATIO_CLAMP, max=_LOG_RATIO_CLAMP)
        ratio_head = torch.where(valid_k, torch.exp(log_ratio_head), torch.ones_like(log_ratio_head))
        w_head = evaluate_is_weight_fn(
            ratio_head, rollout_is=rollout_is, rollout_is_threshold=rollout_is_threshold
        )
        safe_inv_rho = torch.where(rho > 0.0, 1.0 / rho.clamp_min(float(eps)), torch.ones_like(rho))
        w_tail = evaluate_is_weight_fn(
            safe_inv_rho, rollout_is=rollout_is, rollout_is_threshold=rollout_is_threshold
        )
        alpha = torch.where(rho > 0.0, rho * w_tail, torch.zeros_like(rho))
        c_k = torch.where(
            valid_k,
            q_head * w_head - alpha.unsqueeze(-1) * p_head,
            torch.zeros_like(q_head),
        )

    return c_k, rho, p_head_mass, q_head_mass


def compute_score_centering_term_from_logits(
    logits: torch.Tensor,
    rollout_topk_ids: torch.Tensor,
    rollout_topk_log_probs: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    rollout_is: str | None = None,
    rollout_is_threshold: str | float | None = 2.0,
    eps: float = DEFAULT_SCORE_CENTERING_EPS,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-token Top-K Score Centering term :math:`\\sum_{v \\in \\mathcal{H}} c_v \\log p_\\theta(v)` from logits.

    Preserves exact autograd gradients w.r.t. ``logits`` while streaming in
    ``chunk_size`` token slices so eager paths avoid giant float32 ``log_softmax``
    temporaries.

    Args:
        logits: Trainer logits ``(..., V)`` (already temperature-scaled if ``T != 1``).
        rollout_topk_ids: Sampler top-K token IDs ``(..., K)``.
        rollout_topk_log_probs: Sampler top-K log-probabilities ``(..., K)``.
        valid_mask: Optional boolean mask ``(...)``; False positions return 0 with zero grad.

    Returns:
        ``(sc_term, rho, p_head_mass, q_head_mass)`` each of shape ``logits.shape[:-1]`` in ``float32``.
    """
    lead_shape = logits.shape[:-1]
    vocab_size = logits.shape[-1]
    K = rollout_topk_ids.shape[-1]
    if rollout_topk_ids.shape[:-1] != lead_shape or rollout_topk_log_probs.shape != (*lead_shape, K):
        raise ValueError(
            f"Shape mismatch: logits={tuple(logits.shape)}, "
            f"rollout_topk_ids={tuple(rollout_topk_ids.shape)}, "
            f"rollout_topk_log_probs={tuple(rollout_topk_log_probs.shape)}"
        )

    logits_2d = logits.reshape(-1, vocab_size)
    ids_2d = rollout_topk_ids.reshape(-1, K).to(device=logits.device, dtype=torch.int64)
    q_lp_2d = rollout_topk_log_probs.reshape(-1, K).to(device=logits.device, dtype=torch.float32)
    mask_1d = (
        valid_mask.reshape(-1).to(device=logits.device, dtype=torch.bool)
        if valid_mask is not None
        else None
    )
    total_tokens = logits_2d.shape[0]
    if total_tokens == 0:
        empty = logits.new_zeros(lead_shape, dtype=torch.float32)
        return empty, empty.detach(), empty.detach(), empty.detach()

    sc_chunks: list[torch.Tensor] = []
    rho_chunks: list[torch.Tensor] = []
    pmass_chunks: list[torch.Tensor] = []
    qmass_chunks: list[torch.Tensor] = []

    step = max(1, int(chunk_size))
    for start in range(0, total_tokens, step):
        end = min(start + step, total_tokens)
        l_chunk = logits_2d[start:end].to(dtype=torch.float32, copy=True)
        ids_chunk = ids_2d[start:end].clamp(min=0, max=vocab_size - 1)
        q_chunk = q_lp_2d[start:end]
        m_chunk = mask_1d[start:end] if mask_1d is not None else None

        log_p_full = F.log_softmax(l_chunk, dim=-1)
        head_lp = torch.gather(log_p_full, dim=-1, index=ids_chunk)
        c_k, rho, p_mass, q_mass = compute_score_centering_weights(
            head_lp,
            q_chunk,
            valid_mask=m_chunk,
            rollout_is=rollout_is,
            rollout_is_threshold=rollout_is_threshold,
            eps=eps,
        )
        valid_k = torch.isfinite(q_chunk)
        if m_chunk is not None:
            valid_k = valid_k & m_chunk.unsqueeze(-1)
        sc_chunk = (c_k * torch.where(valid_k, head_lp, torch.zeros_like(head_lp))).sum(dim=-1)
        if m_chunk is not None:
            sc_chunk = torch.where(m_chunk, sc_chunk, torch.zeros_like(sc_chunk))

        sc_chunks.append(sc_chunk)
        rho_chunks.append(rho)
        pmass_chunks.append(p_mass)
        qmass_chunks.append(q_mass)

    sc_term = torch.cat(sc_chunks, dim=0).view(lead_shape)
    rho_all = torch.cat(rho_chunks, dim=0).view(lead_shape).detach()
    pmass_all = torch.cat(pmass_chunks, dim=0).view(lead_shape).detach()
    qmass_all = torch.cat(qmass_chunks, dim=0).view(lead_shape).detach()
    return sc_term, rho_all, pmass_all, qmass_all


def score_centering_loss_from_logits(
    logits: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    rollout_token_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    rollout_topk_ids: torch.Tensor | None = None,
    rollout_topk_log_probs: torch.Tensor | None = None,
    rollout_full_log_probs: torch.Tensor | None = None,
    rollout_is: str | None = None,
    rollout_is_threshold: str | float | None = 2.0,
    eps: float = DEFAULT_SCORE_CENTERING_EPS,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Standalone exact or Top-K Score Centering loss directly from logits.

    Supports both:
    - **Full-vocabulary mode** (``rollout_full_log_probs`` of shape ``(..., V)``):
      exact :math:`\\sum_{v \\in \\mathcal{V}} \\operatorname{sg}[q(v) f(p(v)/q(v))] \\log p_\\theta(v)`.
    - **Top-K head + modeled tail mode** (``rollout_topk_ids`` + ``rollout_topk_log_probs``):
      exact arXiv:2609.20807 §3.2 estimator.

    Returns ``(loss, metrics)`` normalized by masked token count (``token-mean``).
    """
    mask_bool = response_mask.to(dtype=torch.bool, device=logits.device)
    mask_f32 = mask_bool.float()
    vocab_size = logits.shape[-1]

    log_p_full = F.log_softmax(logits.float(), dim=-1)
    safe_tokens = sampled_token_ids.to(device=logits.device, dtype=torch.int64).clamp(min=0, max=vocab_size - 1)
    token_logp = torch.gather(log_p_full, dim=-1, index=safe_tokens.unsqueeze(-1)).squeeze(-1)

    q_token_lp = rollout_token_log_probs.to(device=logits.device, dtype=torch.float32)
    with torch.no_grad():
        if rollout_is is None:
            w_sampled = torch.ones_like(token_logp)
        else:
            log_r = (token_logp.detach() - q_token_lp).clamp(min=-_LOG_RATIO_CLAMP, max=_LOG_RATIO_CLAMP)
            w_sampled = evaluate_is_weight_fn(
                torch.exp(log_r),
                rollout_is=rollout_is,
                rollout_is_threshold=rollout_is_threshold,
            )

    if rollout_full_log_probs is not None:
        if rollout_topk_ids is not None or rollout_topk_log_probs is not None:
            raise ValueError("Pass either rollout_full_log_probs or rollout_topk_{ids,log_probs}, not both")
        with torch.no_grad():
            q_full_lp = rollout_full_log_probs.to(device=logits.device, dtype=torch.float32)
            q_full = torch.exp(q_full_lp.clamp(max=0.0))
            if rollout_is is None:
                c_full = q_full
            else:
                log_r_full = (log_p_full.detach() - q_full_lp).clamp(min=-_LOG_RATIO_CLAMP, max=_LOG_RATIO_CLAMP)
                w_full = evaluate_is_weight_fn(
                    torch.exp(log_r_full),
                    rollout_is=rollout_is,
                    rollout_is_threshold=rollout_is_threshold,
                )
                c_full = q_full * w_full
            c_full = torch.where(mask_bool.unsqueeze(-1), c_full, torch.zeros_like(c_full))
        sc_term = (c_full * log_p_full).sum(dim=-1)
        rho = torch.zeros_like(token_logp)
        p_head_mass = torch.ones_like(token_logp)
        q_head_mass = torch.ones_like(token_logp)
    else:
        if rollout_topk_ids is None or rollout_topk_log_probs is None:
            raise ValueError("Score centering requires either rollout_full_log_probs or rollout_topk_{ids,log_probs}")
        sc_term, rho, p_head_mass, q_head_mass = compute_score_centering_term_from_logits(
            logits,
            rollout_topk_ids,
            rollout_topk_log_probs,
            valid_mask=mask_bool,
            rollout_is=rollout_is,
            rollout_is_threshold=rollout_is_threshold,
            eps=eps,
            chunk_size=chunk_size,
        )

    adv = advantages.to(device=logits.device, dtype=torch.float32)
    pg_losses = -adv * (w_sampled * token_logp - sc_term)
    denom = mask_f32.sum().clamp_min(1.0)
    loss = (pg_losses * mask_f32).sum() / denom

    with torch.no_grad():
        kl = ((q_token_lp - token_logp.detach()) * mask_f32).sum() / denom
        metrics = {
            "actor/ppo_kl": float(kl.item()),
            "rollout_corr/sc_tail_ratio": float(((rho * mask_f32).sum() / denom).item()),
            "rollout_corr/sc_head_mass_p": float(((p_head_mass * mask_f32).sum() / denom).item()),
            "rollout_corr/sc_head_mass_q": float(((q_head_mass * mask_f32).sum() / denom).item()),
            "rollout_corr/sc_correction_abs_mean": float(((sc_term.detach().abs() * mask_f32).sum() / denom).item()),
        }
    return loss, metrics


# ---------------------------------------------------------------------------
# Fused chunked linear lm_head autograd Function (zero full-vocab OOM)
# ---------------------------------------------------------------------------


def _token_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute per-token softmax entropy ``H[p] = logsumexp(z) - sum(p * z)`` in fp32."""
    probs = logits.softmax(dim=-1)
    return torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)


class _ChunkedLinearScoreCentering(torch.autograd.Function):
    """Streamed chunked ``lm_head`` projection computing ``(log_probs, entropy, sc_term)``.

    Mirrors VeOmni's ``_ChunkedLinearLogProbs`` / ``_ChunkedLinearTopkDistill``
    so ``use_fused_kernels=true`` runs up to 131K–262K packed tokens without
    materializing ``[total_nnz, vocab_size]`` logits.

    Exact backward gradient for ``sc_term = sum_k c_k * log_softmax(logits)[id_k]``
    (with detached ``c_k``):

    .. math::

       \\frac{\\partial \\text{sc\\_term}}{\\partial z_u}
         = \\sum_{k} c_k (\\delta_{u, \\text{id}_k} - p_u)
         = \\operatorname{scatter\\_add}(c, \\text{id})_u - \\left(\\sum_k c_k\\right) p_u.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_log_probs: torch.Tensor,
        has_topk: torch.Tensor,
        temperature: float,
        chunk_size: int,
        ignore_index: int,
        rollout_is: str | None,
        rollout_is_threshold: str | float | None,
        eps: float,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        ctx.set_materialize_grads(False)
        orig_shape = labels.shape
        orig_hidden_shape = hidden_states.shape
        vocab_size = weight.shape[0]
        K = topk_ids.shape[-1]

        out_requires_grad = hidden_states.requires_grad or weight.requires_grad
        h_2d = hidden_states.reshape(-1, hidden_states.size(-1))
        l_1d = labels.reshape(-1)
        ids_2d = topk_ids.reshape(-1, K)
        qlp_2d = topk_log_probs.reshape(-1, K)
        has_topk_1d = has_topk.reshape(-1).to(dtype=torch.bool)
        T = l_1d.shape[0]
        if ids_2d.shape[0] != T or qlp_2d.shape[0] != T or has_topk_1d.shape[0] != T:
            raise ValueError(
                f"Token count mismatch in _ChunkedLinearScoreCentering: labels={T}, "
                f"topk_ids={ids_2d.shape[0]}, topk_log_probs={qlp_2d.shape[0]}, "
                f"has_topk={has_topk_1d.shape[0]}"
            )

        log_probs = torch.zeros(T, device=h_2d.device, dtype=torch.float32, requires_grad=out_requires_grad)
        entropy = torch.zeros(T, device=h_2d.device, dtype=torch.float32, requires_grad=out_requires_grad)
        sc_term = torch.zeros(T, device=h_2d.device, dtype=torch.float32, requires_grad=out_requires_grad)
        rho_out = torch.zeros(T, device=h_2d.device, dtype=torch.float32)
        pmass_out = torch.zeros(T, device=h_2d.device, dtype=torch.float32)
        qmass_out = torch.zeros(T, device=h_2d.device, dtype=torch.float32)

        step = max(1, int(chunk_size))
        w_fwd = weight if weight.dtype == h_2d.dtype else weight.to(dtype=h_2d.dtype)
        for start in range(0, T, step):
            end = min(start + step, T)
            h_chunk = h_2d[start:end]
            l_chunk = l_1d[start:end]
            has_chunk = has_topk_1d[start:end]

            # Match VeOmni's exact op order: (h @ W^T) / temperature in input dtype, then fp32.
            logits = h_chunk @ w_fwd.t()
            if temperature != 1.0:
                logits = logits / temperature
            logits = logits.float()

            mask = l_chunk != ignore_index
            log_p_full = F.log_softmax(logits, dim=-1)
            safe_labels = l_chunk.clamp(min=0, max=vocab_size - 1).to(dtype=torch.int64)
            lp_chunk = torch.gather(log_p_full, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
            log_probs[start:end] = torch.where(mask, lp_chunk, torch.zeros_like(lp_chunk))

            ent_chunk = _token_entropy_from_logits(logits)
            entropy[start:end] = torch.where(mask, ent_chunk, torch.zeros_like(ent_chunk))

            active_sc = mask & has_chunk
            # Mask directly on device (zero GPU->CPU sync inside the chunk loop).
            ids_chunk = ids_2d[start:end].to(dtype=torch.int64).clamp(min=0, max=vocab_size - 1)
            qlp_chunk = qlp_2d[start:end].float()
            head_lp = torch.gather(log_p_full, dim=-1, index=ids_chunk)
            c_k, rho, p_mass, q_mass = compute_score_centering_weights(
                head_lp,
                qlp_chunk,
                valid_mask=active_sc,
                rollout_is=rollout_is,
                rollout_is_threshold=rollout_is_threshold,
                eps=eps,
            )
            valid_k = torch.isfinite(qlp_chunk) & active_sc.unsqueeze(-1)
            sc_chunk = (c_k * torch.where(valid_k, head_lp, torch.zeros_like(head_lp))).sum(dim=-1)
            zero = torch.zeros_like(sc_chunk)
            sc_term[start:end] = torch.where(active_sc, sc_chunk, zero)
            rho_out[start:end] = torch.where(active_sc, rho, zero)
            pmass_out[start:end] = torch.where(active_sc, p_mass, zero)
            qmass_out[start:end] = torch.where(active_sc, q_mass, zero)

        ctx.save_for_backward(h_2d, weight, l_1d, ids_2d, qlp_2d, has_topk_1d)
        ctx.temperature = float(temperature)
        ctx.chunk_size = step
        ctx.ignore_index = int(ignore_index)
        ctx.rollout_is = rollout_is
        ctx.rollout_is_threshold = rollout_is_threshold
        ctx.eps = float(eps)
        ctx.orig_hidden_shape = orig_hidden_shape

        return (
            log_probs.view(orig_shape),
            entropy.view(orig_shape),
            sc_term.view(orig_shape),
            rho_out.view(orig_shape).detach(),
            pmass_out.view(orig_shape).detach(),
            qmass_out.view(orig_shape).detach(),
        )

    @staticmethod
    def backward(
        ctx,
        dlog_probs: torch.Tensor | None,
        dentropy: torch.Tensor | None,
        dsc_term: torch.Tensor | None,
        _drho: torch.Tensor | None,
        _dpmass: torch.Tensor | None,
        _dqmass: torch.Tensor | None,
    ):
        if dlog_probs is None and dentropy is None and dsc_term is None:
            return (None,) * 12

        h_2d, weight, l_1d, ids_2d, qlp_2d, has_topk_1d = ctx.saved_tensors
        T = l_1d.shape[0]
        vocab_size = weight.shape[0]

        dlp_1d = dlog_probs.reshape(-1).float() if dlog_probs is not None else None
        dent_1d = dentropy.reshape(-1).float() if dentropy is not None else None
        dsc_1d = dsc_term.reshape(-1).float() if dsc_term is not None else None

        dhidden = torch.zeros_like(h_2d) if ctx.needs_input_grad[0] else None
        dweight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        w_bwd = weight if weight.dtype == h_2d.dtype else weight.to(dtype=h_2d.dtype)

        for start in range(0, T, ctx.chunk_size):
            end = min(start + ctx.chunk_size, T)
            h_chunk = h_2d[start:end]
            l_chunk = l_1d[start:end]
            has_chunk = has_topk_1d[start:end]

            dlp_chunk = dlp_1d[start:end] if dlp_1d is not None else None
            dent_chunk = dent_1d[start:end] if dent_1d is not None else None
            dsc_chunk = dsc_1d[start:end] if dsc_1d is not None else None

            logits = h_chunk @ w_bwd.t()
            if ctx.temperature != 1.0:
                logits = logits / ctx.temperature
            logits = logits.float()

            probs = logits.softmax(dim=-1)
            mask_bool = l_chunk != ctx.ignore_index
            mask_f = mask_bool.float()
            dlogits = torch.zeros_like(probs)

            if dlp_chunk is not None:
                safe_labels = l_chunk.clamp(min=0, max=vocab_size - 1).to(dtype=torch.int64).unsqueeze(-1)
                one_hot = torch.zeros_like(probs).scatter_(-1, safe_labels, 1.0)
                dlogits = dlogits + (dlp_chunk * mask_f).unsqueeze(-1) * (one_hot - probs)

            log_p_full: torch.Tensor | None = None
            if dent_chunk is not None:
                log_p_full = logits.log_softmax(dim=-1)
                ent_full = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
                dlogits = dlogits + probs * (log_p_full + ent_full.unsqueeze(-1)) * (-(dent_chunk * mask_f).unsqueeze(-1))

            active_sc = mask_bool & has_chunk
            if dsc_chunk is not None:
                # Mask directly on device (zero GPU->CPU sync and zero extra [chunk, V] buffer).
                if log_p_full is None:
                    log_p_full = logits.log_softmax(dim=-1)
                ids_chunk = ids_2d[start:end].to(dtype=torch.int64).clamp(min=0, max=vocab_size - 1)
                qlp_chunk = qlp_2d[start:end].float()
                head_lp = torch.gather(log_p_full, dim=-1, index=ids_chunk)
                c_k, _, _, _ = compute_score_centering_weights(
                    head_lp,
                    qlp_chunk,
                    valid_mask=active_sc,
                    rollout_is=ctx.rollout_is,
                    rollout_is_threshold=ctx.rollout_is_threshold,
                    eps=ctx.eps,
                )
                c_sum = c_k.sum(dim=-1, keepdim=True)
                masked_dsc = torch.where(active_sc, dsc_chunk, torch.zeros_like(dsc_chunk)).unsqueeze(-1)
                dlogits = dlogits - (masked_dsc * c_sum) * probs
                dlogits.scatter_add_(-1, ids_chunk, masked_dsc * c_k)

            dlogits = dlogits.to(h_chunk.dtype)
            if ctx.temperature != 1.0:
                dlogits = dlogits / ctx.temperature

            if dhidden is not None:
                dhidden[start:end] = dlogits @ w_bwd
            if dweight is not None:
                dweight_chunk = dlogits.t() @ h_chunk
                dweight += dweight_chunk if dweight_chunk.dtype == dweight.dtype else dweight_chunk.to(dtype=dweight.dtype)

        if dhidden is not None:
            dhidden = dhidden.view(ctx.orig_hidden_shape)

        return (dhidden, dweight, None, None, None, None, None, None, None, None, None, None)


def chunked_linear_score_centering(
    hidden_states: torch.Tensor,
    weights: torch.Tensor,
    labels: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_log_probs: torch.Tensor,
    has_topk: torch.Tensor,
    *,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    rollout_is: str | None = None,
    rollout_is_threshold: str | float | None = 2.0,
    eps: float = DEFAULT_SCORE_CENTERING_EPS,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run streamed chunked ``lm_head`` projection + Top-K Score Centering."""
    log_probs, entropy, sc_term, rho, p_mass, q_mass = _ChunkedLinearScoreCentering.apply(
        hidden_states,
        weights,
        labels,
        topk_ids,
        topk_log_probs,
        has_topk,
        float(temperature),
        int(chunk_size),
        int(ignore_index),
        rollout_is,
        rollout_is_threshold,
        float(eps),
    )
    return log_probs, entropy, sc_term, rho.detach(), p_mass.detach(), q_mass.detach()


# ---------------------------------------------------------------------------
# vLLM compact NumPy top-K logprob container, extraction & alignment helpers
# ---------------------------------------------------------------------------


class _CompactLogprobEntry:
    """Lightweight stand-in for ``vllm.logprobs.Logprob`` (only for fallback lookups)."""

    __slots__ = ("logprob", "rank", "decoded_token")

    def __init__(self, logprob: float, rank: int | None = None, decoded_token: str | None = None) -> None:
        self.logprob = logprob
        self.rank = rank
        self.decoded_token = decoded_token


class _CompactLogprobPosition:
    """Zero-dict per-position view over :class:`_CompactTopKLogprobs`.

    Satisfies VeRL's ``vLLMHttpServer.generate`` sampled-token lookup
    (``lp[token_ids[i]].logprob``) in O(1) without materializing ``dict[int, Logprob]``,
    while also supporting dict-like inspection (``items()``, ``__contains__``, etc.).
    """

    __slots__ = ("_owner", "_idx", "_sampled_id", "logprob", "rank", "decoded_token")

    def __init__(
        self,
        owner: "_CompactTopKLogprobs",
        idx: int,
        sampled_id: int,
        sampled_lp: float,
        sampled_rank: int,
    ) -> None:
        self._owner = owner
        self._idx = idx
        self._sampled_id = sampled_id
        self.logprob = sampled_lp
        self.rank = sampled_rank
        self.decoded_token = None

    def __getitem__(self, token_id: int) -> Any:
        if token_id == self._sampled_id:
            return self
        ids_row = self._owner._topk_ids[self._idx]
        lps_row = self._owner._topk_lps[self._idx]
        matches = np.nonzero(ids_row == token_id)[0]
        if matches.size > 0:
            col = int(matches[0])
            lp = float(lps_row[col])
            if np.isfinite(lp):
                return _CompactLogprobEntry(lp, rank=col + 1)
        raise KeyError(token_id)

    def _as_dict(self) -> dict[int, _CompactLogprobEntry]:
        out: dict[int, _CompactLogprobEntry] = {
            self._sampled_id: _CompactLogprobEntry(self.logprob, rank=self.rank)
        }
        ids_row = self._owner._topk_ids[self._idx].tolist()
        lps_row = self._owner._topk_lps[self._idx].tolist()
        for rank_idx, (tid, lp) in enumerate(zip(ids_row, lps_row), start=1):
            if lp != float("-inf") or tid != 0:
                out[int(tid)] = _CompactLogprobEntry(float(lp), rank=rank_idx)
        return out

    def items(self):
        return self._as_dict().items()

    def keys(self):
        return self._as_dict().keys()

    def values(self):
        return self._as_dict().values()

    def __contains__(self, token_id: object) -> bool:
        if token_id == self._sampled_id:
            return True
        if not isinstance(token_id, int):
            return False
        ids_row = self._owner._topk_ids[self._idx]
        lps_row = self._owner._topk_lps[self._idx]
        matches = np.nonzero(ids_row == token_id)[0]
        return bool(matches.size > 0 and np.isfinite(lps_row[int(matches[0])]))

    def __len__(self) -> int:
        return len(self._as_dict())


class _CompactTopKLogprobs:
    """Contiguous NumPy sample-logprobs buffer for vLLM ``LogprobsProcessor``.

    Replaces ``list[dict[int, Logprob]]`` for score-centering requests, avoiding
    per-token 128x detokenization, ``Logprob`` dataclass / ``dict`` allocation,
    GC pressure, and downstream Python dict sorting.
    """

    __slots__ = (
        "_topk",
        "_length",
        "_capacity",
        "_sampled_ids",
        "_sampled_lps",
        "_sampled_ranks",
        "_topk_ids",
        "_topk_lps",
    )

    def __init__(self, topk: int, initial_capacity: int = 256) -> None:
        if topk < 1:
            raise ValueError(f"topk must be >= 1, got {topk}")
        cap = max(1, int(initial_capacity))
        self._topk = int(topk)
        self._length = 0
        self._capacity = cap
        self._sampled_ids = np.empty((cap,), dtype=np.int32)
        self._sampled_lps = np.empty((cap,), dtype=np.float32)
        self._sampled_ranks = np.empty((cap,), dtype=np.int32)
        self._topk_ids = np.empty((cap, self._topk), dtype=np.int32)
        self._topk_lps = np.empty((cap, self._topk), dtype=np.float32)

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._capacity:
            return
        new_cap = max(self._capacity * 2, needed)
        n = self._length
        new_s_ids = np.empty((new_cap,), dtype=np.int32)
        new_s_lps = np.empty((new_cap,), dtype=np.float32)
        new_s_ranks = np.empty((new_cap,), dtype=np.int32)
        new_tk_ids = np.empty((new_cap, self._topk), dtype=np.int32)
        new_tk_lps = np.empty((new_cap, self._topk), dtype=np.float32)
        if n > 0:
            new_s_ids[:n] = self._sampled_ids[:n]
            new_s_lps[:n] = self._sampled_lps[:n]
            new_s_ranks[:n] = self._sampled_ranks[:n]
            new_tk_ids[:n] = self._topk_ids[:n]
            new_tk_lps[:n] = self._topk_lps[:n]
        self._sampled_ids = new_s_ids
        self._sampled_lps = new_s_lps
        self._sampled_ranks = new_s_ranks
        self._topk_ids = new_tk_ids
        self._topk_lps = new_tk_lps
        self._capacity = new_cap

    def append_from_logprobs_lists(self, logprobs_lists: Any) -> float:
        """Append all positions from a vLLM ``LogprobsLists`` in vectorized NumPy."""
        token_ids_np, logprobs_np, ranks_np = logprobs_lists[0], logprobs_lists[1], logprobs_lists[2]
        n = int(logprobs_np.shape[0])
        if n == 0:
            return 0.0
        s = self._length
        e = s + n
        self._ensure_capacity(e)

        sampled_lps = logprobs_np[:, 0]
        self._sampled_ids[s:e] = token_ids_np[:, 0]
        self._sampled_lps[s:e] = sampled_lps
        self._sampled_ranks[s:e] = ranks_np

        avail = min(self._topk, int(logprobs_np.shape[1]) - 1)
        if avail > 0:
            self._topk_ids[s:e, :avail] = token_ids_np[:, 1 : 1 + avail]
            self._topk_lps[s:e, :avail] = logprobs_np[:, 1 : 1 + avail]
        if avail < self._topk:
            self._topk_ids[s:e, avail:] = 0
            self._topk_lps[s:e, avail:] = float("-inf")

        self._length = e
        return float(sampled_lps.sum())

    def to_topk_arrays(self, topk: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous, exact-length ``(int32 [T, K], float32 [T, K])`` arrays."""
        k = self._topk if topk is None else int(topk)
        n = self._length
        if n == 0:
            return np.empty((0, k), dtype=np.int32), np.empty((0, k), dtype=np.float32)
        if k == self._topk:
            if n == self._capacity:
                return self._topk_ids, self._topk_lps
            return self._topk_ids[:n].copy(), self._topk_lps[:n].copy()
        if k < self._topk:
            return (
                np.ascontiguousarray(self._topk_ids[:n, :k].copy()),
                np.ascontiguousarray(self._topk_lps[:n, :k].copy()),
            )
        ids_out = np.zeros((n, k), dtype=np.int32)
        lps_out = np.full((n, k), float("-inf"), dtype=np.float32)
        ids_out[:, : self._topk] = self._topk_ids[:n]
        lps_out[:, : self._topk] = self._topk_lps[:n]
        return ids_out, lps_out

    def __len__(self) -> int:
        return self._length

    def __bool__(self) -> bool:
        return self._length > 0

    def __iter__(self):
        n = self._length
        if n == 0:
            return
        s_ids = self._sampled_ids[:n].tolist()
        s_lps = self._sampled_lps[:n].tolist()
        s_ranks = self._sampled_ranks[:n].tolist()
        for i in range(n):
            yield _CompactLogprobPosition(self, i, s_ids[i], s_lps[i], s_ranks[i])

    def __getitem__(self, index: int | slice):
        n = self._length
        if isinstance(index, int):
            idx = index + n if index < 0 else index
            if idx < 0 or idx >= n:
                raise IndexError(index)
            return _CompactLogprobPosition(
                self,
                idx,
                int(self._sampled_ids[idx]),
                float(self._sampled_lps[idx]),
                int(self._sampled_ranks[idx]),
            )
        if isinstance(index, slice):
            start, stop, step = index.indices(n)
            idxs = range(start, stop, step)
            m = len(idxs)
            out = _CompactTopKLogprobs(self._topk, initial_capacity=max(1, m))
            if m > 0:
                if step == 1:
                    out._sampled_ids[:m] = self._sampled_ids[start:stop]
                    out._sampled_lps[:m] = self._sampled_lps[start:stop]
                    out._sampled_ranks[:m] = self._sampled_ranks[start:stop]
                    out._topk_ids[:m] = self._topk_ids[start:stop]
                    out._topk_lps[:m] = self._topk_lps[start:stop]
                else:
                    idx_arr = np.arange(start, stop, step, dtype=np.int64)
                    out._sampled_ids[:m] = self._sampled_ids[idx_arr]
                    out._sampled_lps[:m] = self._sampled_lps[idx_arr]
                    out._sampled_ranks[:m] = self._sampled_ranks[idx_arr]
                    out._topk_ids[:m] = self._topk_ids[idx_arr]
                    out._topk_lps[:m] = self._topk_lps[idx_arr]
                out._length = m
            return out
        raise TypeError(f"Invalid index type: {type(index).__name__}")

    def extend(self, other: "_CompactTopKLogprobs") -> None:
        m = len(other)
        if m == 0:
            return
        if not isinstance(other, _CompactTopKLogprobs):
            raise TypeError(f"Cannot extend _CompactTopKLogprobs with {type(other).__name__}")
        s = self._length
        e = s + m
        self._ensure_capacity(e)
        self._sampled_ids[s:e] = other._sampled_ids[:m]
        self._sampled_lps[s:e] = other._sampled_lps[:m]
        self._sampled_ranks[s:e] = other._sampled_ranks[:m]
        avail = min(self._topk, other._topk)
        self._topk_ids[s:e, :avail] = other._topk_ids[:m, :avail]
        self._topk_lps[s:e, :avail] = other._topk_lps[:m, :avail]
        if avail < self._topk:
            self._topk_ids[s:e, avail:] = 0
            self._topk_lps[s:e, avail:] = float("-inf")
        self._length = e


def _fill_topk_row_from_mapping(
    lp_dict: Mapping[int, Any],
    topk: int,
    ids_out: np.ndarray,
    lps_out: np.ndarray,
    row_idx: int,
) -> None:
    """Populate row ``row_idx`` of ``(ids_out, lps_out)`` from a per-token logprob dict."""
    if not lp_dict:
        return
    ranked: list[tuple[int, float, int]] = []
    unranked: list[tuple[float, int]] = []
    for tok_id, entry in lp_dict.items():
        tid = int(tok_id)
        lp_val = float(entry.logprob)
        rank = getattr(entry, "rank", None)
        if rank is not None and rank >= 1:
            ranked.append((int(rank), lp_val, tid))
        else:
            unranked.append((lp_val, tid))

    if ranked:
        ranked.sort(key=lambda item: item[0])
        chosen = [(tid, lp_val) for _, lp_val, tid in ranked[:topk]]
        if len(chosen) < topk and unranked:
            unranked.sort(key=lambda item: item[0], reverse=True)
            seen = {tid for tid, _ in chosen}
            for lp_val, tid in unranked:
                if tid not in seen:
                    chosen.append((tid, lp_val))
                    seen.add(tid)
                    if len(chosen) >= topk:
                        break
    else:
        unranked.sort(key=lambda item: item[0], reverse=True)
        chosen = [(tid, lp_val) for lp_val, tid in unranked[:topk]]

    for col, (tid, lp_val) in enumerate(chosen):
        ids_out[row_idx, col] = tid
        lps_out[row_idx, col] = lp_val


def _is_flat_logprobs_container(obj: Any) -> bool:
    return (
        hasattr(obj, "start_indices")
        and hasattr(obj, "end_indices")
        and hasattr(obj, "token_ids")
        and hasattr(obj, "logprobs")
        and hasattr(obj, "ranks")
    )


def extract_vllm_output_topk_logprobs(
    completion_output: Any,
    topk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-token top-K ``(token_ids, log_probs)`` NumPy arrays from a vLLM ``CompletionOutput``.

    Returns contiguous ``(int32 [M, topk], float32 [M, topk])`` arrays. Uses an
    O(1) NumPy slice when ``completion_output.logprobs`` is backed by
    :class:`_CompactTopKLogprobs`, reads primitive lists directly for vLLM's
    ``FlatLogprobs`` without constructing per-position ``dict[int, Logprob]``,
    and handles legacy ``list[dict[int, Logprob]]`` (including ``K + 1`` dicts
    when the sampled token lies outside the top-K, unranked entries, and short
    vocabularies padded with ``(0, -inf)``).
    """
    raw_steps = getattr(completion_output, "logprobs", None)
    if not raw_steps:
        return np.empty((0, topk), dtype=np.int32), np.empty((0, topk), dtype=np.float32)

    if isinstance(raw_steps, _CompactTopKLogprobs):
        return raw_steps.to_topk_arrays(topk)

    if _is_flat_logprobs_container(raw_steps):
        starts = raw_steps.start_indices
        ends = raw_steps.end_indices
        flat_tids = raw_steps.token_ids
        flat_lps = raw_steps.logprobs
        flat_ranks = raw_steps.ranks
        num_steps = len(starts)
        ids_out = np.zeros((num_steps, topk), dtype=np.int32)
        lps_out = np.full((num_steps, topk), float("-inf"), dtype=np.float32)
        for pos in range(num_steps):
            start = starts[pos]
            end = ends[pos]
            span = end - start
            if span <= 0:
                continue
            # Fast path for vLLM's FlatLogprobs.append_fast layout:
            # [sampled, top1, top2, ..., topM] with ranks [sampled_rank, 1, 2, ..., M].
            if (
                span >= 2
                and flat_ranks[start + 1] == 1
                and flat_ranks[end - 1] == span - 1
                and (
                    (flat_ranks[start] is not None and flat_ranks[start] > span - 1)
                    or (
                        flat_ranks[start] is not None
                        and 1 <= flat_ranks[start] <= span - 1
                        and flat_tids[start] == flat_tids[start + flat_ranks[start]]
                    )
                )
            ):
                avail = min(topk, span - 1)
                ids_out[pos, :avail] = flat_tids[start + 1 : start + 1 + avail]
                lps_out[pos, :avail] = flat_lps[start + 1 : start + 1 + avail]
                continue
            # General fallback (e.g. FlatLogprobs populated via append(dict)).
            dedup: dict[int, _CompactLogprobEntry] = {}
            for idx in range(start, end):
                dedup[int(flat_tids[idx])] = _CompactLogprobEntry(float(flat_lps[idx]), rank=flat_ranks[idx])
            _fill_topk_row_from_mapping(dedup, topk, ids_out, lps_out, pos)
        return ids_out, lps_out

    num_steps = len(raw_steps)
    ids_out = np.zeros((num_steps, topk), dtype=np.int32)
    lps_out = np.full((num_steps, topk), float("-inf"), dtype=np.float32)
    for pos, lp_dict in enumerate(raw_steps):
        if lp_dict:
            _fill_topk_row_from_mapping(lp_dict, topk, ids_out, lps_out, pos)
    return ids_out, lps_out


def _to_owned_2d_tensor(raw: Any, *, dtype: torch.dtype, np_dtype: Any) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        return raw.to(dtype=dtype)
    if isinstance(raw, np.ndarray):
        arr = raw
        if arr.dtype != np_dtype or not arr.flags.c_contiguous or not arr.flags.writeable:
            arr = np.array(arr, dtype=np_dtype, order="C", copy=True)
        return torch.from_numpy(arr)
    return torch.tensor(raw, dtype=dtype)


def align_response_topk_tensors(
    raw_topk_ids: list[list[int]] | np.ndarray | torch.Tensor,
    raw_topk_log_probs: list[list[float]] | np.ndarray | torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align raw generated top-K arrays/lists/tensors to ``response_mask`` (shape ``[R, K]``).

    Generated assistant tokens (``response_mask == 1``) receive their captured
    sampler top-K entries in order; non-generated or masked positions receive
    ``(0, -inf)``. Truncation to ``max_response_length`` is handled naturally.
    """
    resp_len = int(response_mask.shape[0])
    mask_bool = response_mask.to(dtype=torch.bool)
    all_generated = resp_len > 0 and bool(mask_bool.all())

    # Fast single-copy path for single-turn RL (response_mask all 1s) backed by NumPy:
    # slices to resp_len before copying so Ray Plasma shared memory is never pinned
    # and no PyTorch non-writable warning is emitted.
    if (
        all_generated
        and isinstance(raw_topk_ids, np.ndarray)
        and isinstance(raw_topk_log_probs, np.ndarray)
    ):
        if (
            raw_topk_ids.ndim != 2
            or raw_topk_log_probs.ndim != 2
            or raw_topk_ids.shape != raw_topk_log_probs.shape
        ):
            raise ValueError(
                f"Expected matching 2D top-K tensors [M, K], got ids={tuple(raw_topk_ids.shape)}, "
                f"log_probs={tuple(raw_topk_log_probs.shape)}"
            )
        if raw_topk_ids.shape[0] >= resp_len:
            ids_owned = np.array(raw_topk_ids[:resp_len], dtype=np.int32, order="C", copy=True)
            lps_owned = np.array(raw_topk_log_probs[:resp_len], dtype=np.float32, order="C", copy=True)
            return torch.from_numpy(ids_owned), torch.from_numpy(lps_owned)

    ids_src = _to_owned_2d_tensor(raw_topk_ids, dtype=torch.int32, np_dtype=np.int32)
    lps_src = _to_owned_2d_tensor(raw_topk_log_probs, dtype=torch.float32, np_dtype=np.float32)
    if ids_src.ndim != 2 or lps_src.ndim != 2 or ids_src.shape != lps_src.shape:
        raise ValueError(
            f"Expected matching 2D top-K tensors [M, K], got ids={tuple(ids_src.shape)}, "
            f"log_probs={tuple(lps_src.shape)}"
        )
    K = int(ids_src.shape[1])
    if all_generated and int(ids_src.shape[0]) >= resp_len:
        return ids_src[:resp_len].contiguous().clone(), lps_src[:resp_len].contiguous().clone()

    aligned_ids = torch.zeros((resp_len, K), dtype=torch.int32)
    aligned_lps = torch.full((resp_len, K), float("-inf"), dtype=torch.float32)

    gen_positions = torch.nonzero(mask_bool, as_tuple=False).squeeze(-1)
    n_copy = min(int(gen_positions.numel()), int(ids_src.shape[0]))
    if n_copy > 0:
        dst = gen_positions[:n_copy]
        aligned_ids[dst] = ids_src[:n_copy]
        aligned_lps[dst] = lps_src[:n_copy]
    return aligned_ids, aligned_lps


def pack_response_topk_to_rmpad(
    micro_batch: Any,
    *,
    pad_size: int = 0,
    use_ulysses_sp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter response-only ``rollout_topk_{ids,log_probs}`` into causal packed ``input_ids`` layout.

    For each sample :math:`i` with prompt length :math:`P_i`, response length
    :math:`R_i`, and cumulative sequence offset :math:`O_i = \\sum_{j \\le i}(P_j + R_j)`,
    ``input_ids_rmpad_rolled[O_i - R_i - 1 : O_i - 1]`` predicts response tokens
    ``0 .. R_i - 1`` (matching ``verl.workers.utils.padding.no_padding_2_padding``).
    Works uniformly for both text-only and multimodal (mRoPE) jagged/dense batches.
    """
    input_ids = micro_batch["input_ids"]
    prompts = micro_batch["prompts"]
    responses = micro_batch["responses"]
    topk_ids = micro_batch["rollout_topk_ids"]
    topk_lps = micro_batch["rollout_topk_log_probs"]

    device = input_ids.values().device if input_ids.is_nested else input_ids.device

    if prompts.is_nested:
        prompt_lens = prompts.offsets().diff().to(dtype=torch.int64)
        response_lens = responses.offsets().diff().to(dtype=torch.int64)
    else:
        attention_mask = micro_batch.get("attention_mask", None)
        if attention_mask is not None and not attention_mask.is_nested:
            prompt_lens = attention_mask[:, : prompts.shape[1]].sum(dim=1).to(dtype=torch.int64)
            response_lens = attention_mask[:, prompts.shape[1] :].sum(dim=1).to(dtype=torch.int64)
        else:
            prompt_lens = torch.full((prompts.shape[0],), prompts.shape[1], dtype=torch.int64)
            response_lens = torch.full((responses.shape[0],), responses.shape[1], dtype=torch.int64)

    bsz = int(response_lens.numel())
    if topk_ids.is_nested:
        ids_vals = topk_ids.values().to(device=device, dtype=torch.int32)
        lps_vals = topk_lps.values().to(device=device, dtype=torch.float32)
        resp_offsets = topk_ids.offsets().to(dtype=torch.int64)
        K = int(ids_vals.shape[-1])
        meta_parts = (prompt_lens, response_lens, resp_offsets)
        meta_dev = next((t.device for t in meta_parts if t.is_cuda), meta_parts[0].device)
        meta = torch.cat([t.to(device=meta_dev) for t in meta_parts], dim=0).tolist()
        prompt_lens_list = meta[:bsz]
        response_lens_list = meta[bsz : 2 * bsz]
        resp_offsets_list = meta[2 * bsz :]
        per_sample_ids = [
            ids_vals[resp_offsets_list[i] : resp_offsets_list[i + 1]] for i in range(bsz)
        ]
        per_sample_lps = [
            lps_vals[resp_offsets_list[i] : resp_offsets_list[i + 1]] for i in range(bsz)
        ]
    else:
        ids_dense = topk_ids.to(device=device, dtype=torch.int32)
        lps_dense = topk_lps.to(device=device, dtype=torch.float32)
        K = int(ids_dense.shape[-1])
        meta_parts = (prompt_lens, response_lens)
        meta_dev = next((t.device for t in meta_parts if t.is_cuda), meta_parts[0].device)
        meta = torch.cat([t.to(device=meta_dev) for t in meta_parts], dim=0).tolist()
        prompt_lens_list = meta[:bsz]
        response_lens_list = meta[bsz:]
        per_sample_ids = [ids_dense[i, : response_lens_list[i]] for i in range(bsz)]
        per_sample_lps = [lps_dense[i, : response_lens_list[i]] for i in range(bsz)]

    seq_offsets_list: list[int] = []
    running = 0
    for plen, rlen in zip(prompt_lens_list, response_lens_list, strict=True):
        running += plen + rlen
        seq_offsets_list.append(running)
    total_nnz = running

    packed_ids = torch.zeros((total_nnz, K), dtype=torch.int32, device=device)
    packed_lps = torch.full((total_nnz, K), float("-inf"), dtype=torch.float32, device=device)
    packed_has = torch.zeros((total_nnz,), dtype=torch.bool, device=device)

    for i in range(bsz):
        rlen = response_lens_list[i]
        plen = prompt_lens_list[i]
        if rlen <= 0:
            continue
        if plen <= 0:
            raise ValueError(f"Expected prompt_len > 0 for causal response alignment, got {plen}")
        end_pos = seq_offsets_list[i] - 1
        start_pos = end_pos - rlen
        s_ids = per_sample_ids[i]
        s_lps = per_sample_lps[i]
        copy_len = min(rlen, int(s_ids.shape[0]))
        if copy_len > 0:
            packed_ids[start_pos : start_pos + copy_len] = s_ids[:copy_len]
            packed_lps[start_pos : start_pos + copy_len] = s_lps[:copy_len]
            packed_has[start_pos : start_pos + copy_len] = torch.isfinite(s_lps[:copy_len]).any(dim=-1)

    if pad_size > 0:
        packed_ids = torch.cat([packed_ids, packed_ids.new_zeros((pad_size, K))], dim=0)
        packed_lps = torch.cat([packed_lps, packed_lps.new_full((pad_size, K), float("-inf"))], dim=0)
        packed_has = torch.cat([packed_has, packed_has.new_zeros((pad_size,))], dim=0)

    if use_ulysses_sp:
        from verl.utils.ulysses import slice_input_tensor

        packed_ids = slice_input_tensor(packed_ids, dim=0, padding=False)
        packed_lps = slice_input_tensor(packed_lps, dim=0, padding=False)
        packed_has = slice_input_tensor(packed_has, dim=0, padding=False)

    return packed_ids, packed_lps, packed_has


# ---------------------------------------------------------------------------
# VeRL 0.9.1 Policy Loss registration ("score_centering")
# ---------------------------------------------------------------------------


def compute_policy_loss_score_centering(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Any = None,
    rollout_is_weights: torch.Tensor | None = None,
    *,
    sc_correction: torch.Tensor | None = None,
    sc_aux_metrics: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """VeRL registered policy loss ``"score_centering"`` (Marek & Ryabinin, arXiv:2609.20807).

    Implements bypass-mode policy gradient with additive Score Centering
    (optionally composed with token-level TIS / IcePop and/or rejection sampling
    via ``config.policy_loss.rollout_correction``):

    .. math::

       \\mathcal{L} = \\operatorname{agg\\_loss}\\!\\Bigl(
         -A_t \\cdot \\bigl(w_t \\log p_\\theta(y_t) - \\text{sc\\_correction}_t\\bigr),\\;
         \\text{effective\\_mask}
       \\Bigr)

    where ``sc_correction`` carries the exact gradient
    :math:`\\sum_{v \\in \\mathcal{H}_t} c_{t,v} \\nabla_\\theta \\log p_\\theta(v)`
    produced by :class:`_ChunkedLinearScoreCentering` (or eager logits fallback).
    """
    from verl.trainer.ppo.core_algos import agg_loss
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask
    import verl.utils.torch_functional as verl_F

    if config is None:
        raise ValueError("ActorConfig must be provided for score_centering policy loss")

    active_inputs: _LossSCInputs | None = getattr(_THREAD_LOCAL, "sc_loss_inputs", None)
    if sc_correction is None and active_inputs is not None:
        sc_correction = active_inputs.sc_correction
    if sc_aux_metrics is None and active_inputs is not None:
        sc_aux_metrics = active_inputs.aux_metrics

    if sc_correction is None:
        raise RuntimeError(
            "policy_loss.loss_mode='score_centering' requires 'sc_correction' from top-K "
            "rollout logprobs (rollout_topk_ids / rollout_topk_log_probs). Ensure "
            "actor_rollout_ref.rollout.custom.score_centering=true and "
            "VERL_USE_EXTERNAL_MODULES includes invariant_kernel.integrations.verl.score_centering."
        )

    rollout_corr_config = _cfg_get(_cfg_get(config, "policy_loss", None), "rollout_correction", None)
    rollout_is = _cfg_get(rollout_corr_config, "rollout_is", None)
    rollout_is_threshold = _cfg_get(rollout_corr_config, "rollout_is_threshold", 2.0)
    rollout_is_batch_normalize = bool(_cfg_get(rollout_corr_config, "rollout_is_batch_normalize", False))
    rollout_rs = _cfg_get(rollout_corr_config, "rollout_rs", None)
    rollout_rs_threshold = _cfg_get(rollout_corr_config, "rollout_rs_threshold", None)

    rollout_log_prob = old_log_prob
    sc_corr = sc_correction.to(device=log_prob.device, dtype=log_prob.dtype)
    if not response_mask.to(dtype=torch.bool).any():
        zero_loss = (log_prob * 0.0 + sc_corr * 0.0).sum()
        return zero_loss, {
            "actor/ppo_kl": 0.0,
            "rollout_corr/sc_correction_abs_mean": 0.0,
        }

    with torch.no_grad():
        rollout_is_weights_proto, modified_response_mask, rollout_metrics = (
            compute_rollout_correction_and_rejection_mask(
                old_log_prob=log_prob,
                rollout_log_prob=rollout_log_prob,
                response_mask=response_mask,
                rollout_is=rollout_is,
                rollout_is_threshold=rollout_is_threshold,
                rollout_is_batch_normalize=rollout_is_batch_normalize,
                rollout_rs=rollout_rs,
                rollout_rs_threshold=rollout_rs_threshold,
            )
        )

    computed_is_weights = (
        rollout_is_weights_proto.batch["rollout_is_weights"]
        if rollout_is_weights_proto is not None
        else rollout_is_weights
    )
    effective_mask = modified_response_mask

    if computed_is_weights is not None:
        pg_losses = -advantages * (computed_is_weights * log_prob - sc_corr)
    else:
        pg_losses = -advantages * (log_prob - sc_corr)

    global_batch_info = _cfg_get(config, "global_batch_info", None) or {}
    pg_loss = agg_loss(
        loss_mat=pg_losses,
        loss_mask=effective_mask,
        loss_agg_mode=loss_agg_mode,
        **global_batch_info,
    )

    negative_approx_kl = log_prob - rollout_log_prob
    kl_divergence = verl_F.masked_mean(-negative_approx_kl, effective_mask)
    sc_abs_mean = verl_F.masked_mean(sc_corr.detach().abs(), effective_mask)

    pg_metrics: dict[str, Any] = {
        "actor/ppo_kl": kl_divergence.detach().item(),
        "rollout_corr/sc_correction_abs_mean": sc_abs_mean.detach().item(),
    }
    if sc_aux_metrics:
        for key, tensor in sc_aux_metrics.items():
            val = verl_F.masked_mean(tensor.to(device=effective_mask.device, dtype=torch.float32), effective_mask)
            pg_metrics[f"rollout_corr/{key}"] = val.detach().item()
    pg_metrics.update(rollout_metrics)
    return pg_loss, pg_metrics


# ---------------------------------------------------------------------------
# Idempotent, config-gated VeRL 0.9.1 + VeOmni + vLLM runtime hooks
# ---------------------------------------------------------------------------


def _register_verl_policy_loss() -> bool:
    try:
        from verl.trainer.ppo import core_algos
    except Exception:
        return False
    registry = getattr(core_algos, "POLICY_LOSS_REGISTRY", None)
    if isinstance(registry, dict) and "score_centering" not in registry:
        core_algos.register_policy_loss("score_centering")(compute_policy_loss_score_centering)
        return True
    return isinstance(registry, dict) and "score_centering" in registry


def _patch_vllm_logprobs_processor() -> bool:
    """Bypass vLLM's 128x detokenize and ``dict[int, Logprob]`` loop for score-centering requests.

    Strictly gated on ``_ACTIVE_COMPACT_TOPK_REQS`` (empty when score centering is
    disabled), so non-score-centering requests and all other arms execute vLLM's
    stock ``LogprobsProcessor`` untouched.
    """
    try:
        from vllm.v1.engine import logprobs as vllm_lp_mod
    except Exception:
        return False

    proc_cls = getattr(vllm_lp_mod, "LogprobsProcessor", None)
    orig_from_new = getattr(proc_cls, "from_new_request", None) if proc_cls is not None else None
    orig_update_sample = getattr(proc_cls, "_update_sample_logprobs", None) if proc_cls is not None else None
    if orig_from_new is None or orig_update_sample is None:
        return False
    if getattr(orig_from_new, "_sc_topk_patched", False) and getattr(orig_update_sample, "_sc_topk_patched", False):
        return True

    orig_from_new_fn = getattr(orig_from_new, "__func__", orig_from_new)

    @functools.wraps(orig_from_new_fn)
    def _wrapped_from_new_request(cls, tokenizer, request):
        if _ACTIVE_COMPACT_TOPK_REQS:
            req_key = getattr(request, "external_req_id", None) or getattr(request, "request_id", None)
            topk = _ACTIVE_COMPACT_TOPK_REQS.get(req_key) if req_key is not None else None
            if topk is not None:
                sp = getattr(request, "sampling_params", None)
                num_logprobs = getattr(sp, "num_logprobs", None)
                if (
                    sp is not None
                    and num_logprobs is not None
                    and num_logprobs > 0
                    and not getattr(sp, "logprob_token_ids", None)
                ):
                    prompt_tok = tokenizer if getattr(sp, "prompt_logprobs", None) is not None else None
                    proc = orig_from_new_fn(cls, prompt_tok, request)
                    max_tokens = getattr(sp, "max_tokens", None)
                    init_cap = (
                        min(int(max_tokens), 512)
                        if isinstance(max_tokens, int) and max_tokens > 0
                        else 256
                    )
                    proc.logprobs = _CompactTopKLogprobs(
                        topk=min(int(topk), int(num_logprobs)),
                        initial_capacity=init_cap,
                    )
                    return proc
        return orig_from_new_fn(cls, tokenizer, request)

    @functools.wraps(orig_update_sample)
    def _wrapped_update_sample_logprobs(self, logprobs_lists):
        lp = self.logprobs
        if isinstance(lp, _CompactTopKLogprobs):
            delta_cum = lp.append_from_logprobs_lists(logprobs_lists)
            if self.cumulative_logprob is not None:
                self.cumulative_logprob += delta_cum
            return None
        return orig_update_sample(self, logprobs_lists)

    _wrapped_from_new_request._sc_topk_patched = True
    _wrapped_from_new_request._sc_orig_fn = orig_from_new_fn
    _wrapped_update_sample_logprobs._sc_topk_patched = True
    _wrapped_update_sample_logprobs._sc_orig_fn = orig_update_sample

    proc_cls.from_new_request = classmethod(_wrapped_from_new_request)
    proc_cls._update_sample_logprobs = _wrapped_update_sample_logprobs
    return True


def _patch_vllm_server_topk_capture() -> bool:
    try:
        from verl.workers.rollout.vllm_rollout import vllm_async_server
    except Exception:
        return False

    server_cls = getattr(vllm_async_server, "vLLMHttpServer", None)
    orig_generate = getattr(server_cls, "generate", None) if server_cls is not None else None
    if orig_generate is None:
        return False
    if getattr(orig_generate, "_sc_topk_patched", False):
        return True

    def _ensure_engine_wrapped(server: Any) -> None:
        engine = getattr(server, "engine", None)
        if engine is None:
            return
        cur_eng_gen = getattr(engine, "generate", None)
        if cur_eng_gen is None or getattr(cur_eng_gen, "_sc_topk_engine_wrapped", False):
            return

        pending_topk: dict[str, int] = server.__dict__.setdefault("_sc_pending_topk", {})
        captured_topk: dict[str, tuple[np.ndarray, np.ndarray]] = server.__dict__.setdefault(
            "_sc_captured_topk", {}
        )

        @functools.wraps(cur_eng_gen)
        async def _wrapped_engine_generate(prompt, sampling_params, request_id, *args, **kwargs):
            topk = pending_topk.get(request_id)
            compact_registered = False
            if topk is not None and getattr(sampling_params, "logprobs", None) is not None:
                sampling_params.logprobs = topk
                # VeRL vLLMHttpServer.generate is token-in-token-out and never reads
                # CompletionOutput.text or Logprob.decoded_token; disable detokenize
                # whenever no stop strings require incremental text decoding.
                if not getattr(sampling_params, "stop", None) and hasattr(sampling_params, "detokenize"):
                    sampling_params.detokenize = False
                _ACTIVE_COMPACT_TOPK_REQS[request_id] = topk
                compact_registered = True
            last_output = None
            try:
                async for out in cur_eng_gen(prompt, sampling_params, request_id, *args, **kwargs):
                    last_output = out
                    yield out
            finally:
                if compact_registered:
                    _ACTIVE_COMPACT_TOPK_REQS.pop(request_id, None)
            if topk is not None and last_output is not None and getattr(last_output, "outputs", None):
                comp = last_output.outputs[0]
                if getattr(comp, "logprobs", None):
                    captured_topk[request_id] = extract_vllm_output_topk_logprobs(comp, topk)

        _wrapped_engine_generate._sc_topk_engine_wrapped = True
        engine.generate = _wrapped_engine_generate

    @functools.wraps(orig_generate)
    async def _wrapped_generate(self, prompt_ids, sampling_params, request_id, *args, **kwargs):
        topk = get_score_centering_topk(getattr(self, "config", None))
        if topk is None or not sampling_params.get("logprobs", False):
            return await orig_generate(self, prompt_ids, sampling_params, request_id, *args, **kwargs)

        _ensure_engine_wrapped(self)
        pending_topk = self.__dict__.setdefault("_sc_pending_topk", {})
        captured_topk = self.__dict__.setdefault("_sc_captured_topk", {})
        pending_topk[request_id] = topk
        try:
            token_output = await orig_generate(self, prompt_ids, sampling_params, request_id, *args, **kwargs)
        finally:
            pending_topk.pop(request_id, None)
            captured = captured_topk.pop(request_id, None)

        if captured is not None and getattr(token_output, "token_ids", None):
            token_output.extra_fields["rollout_topk_ids"] = captured[0]
            token_output.extra_fields["rollout_topk_log_probs"] = captured[1]
        return token_output

    _wrapped_generate._sc_topk_patched = True
    _wrapped_generate._sc_orig_generate = orig_generate
    server_cls.generate = _wrapped_generate
    return True


def _patch_agent_loop_compute_score() -> bool:
    """Prevent ``rollout_topk_*`` arrays from being shipped over Ray to ``RewardLoopWorker``."""
    try:
        from verl.experimental.agent_loop import agent_loop as agent_loop_mod
    except Exception:
        return False

    worker_cls = getattr(agent_loop_mod, "AgentLoopWorker", None)
    orig_compute_score = getattr(worker_cls, "_compute_score", None) if worker_cls is not None else None
    if orig_compute_score is None:
        return False
    if getattr(orig_compute_score, "_sc_topk_patched", False):
        return True

    @functools.wraps(orig_compute_score)
    async def _wrapped_compute_score(self, outputs, kwargs):
        stashed: list[tuple[dict[str, Any], Any, Any]] = []
        for out in outputs:
            ef = getattr(out, "extra_fields", None)
            if isinstance(ef, dict) and ("rollout_topk_ids" in ef or "rollout_topk_log_probs" in ef):
                stashed.append((ef, ef.pop("rollout_topk_ids", None), ef.pop("rollout_topk_log_probs", None)))
        try:
            return await orig_compute_score(self, outputs, kwargs=kwargs)
        finally:
            for ef, ids_val, lps_val in stashed:
                if ids_val is not None:
                    ef["rollout_topk_ids"] = ids_val
                if lps_val is not None:
                    ef["rollout_topk_log_probs"] = lps_val

    _wrapped_compute_score._sc_topk_patched = True
    _wrapped_compute_score._sc_orig_fn = orig_compute_score
    worker_cls._compute_score = _wrapped_compute_score
    return True


def _patch_agent_loop_output() -> bool:
    try:
        from verl.experimental.agent_loop import agent_loop as agent_loop_mod
    except Exception:
        return False

    output_cls = getattr(agent_loop_mod, "AgentLoopOutput", None)
    orig_as_dict = getattr(output_cls, "as_dict", None) if output_cls is not None else None
    if orig_as_dict is None:
        return False
    if getattr(orig_as_dict, "_sc_topk_patched", False):
        return True

    @functools.wraps(orig_as_dict)
    def _wrapped_as_dict(self) -> dict[str, Any]:
        out = orig_as_dict(self)
        extra_fields = out.get("extra_fields")
        if not isinstance(extra_fields, dict):
            return out
        raw_ids = extra_fields.pop("rollout_topk_ids", None)
        raw_lps = extra_fields.pop("rollout_topk_log_probs", None)
        if raw_ids is not None and raw_lps is not None:
            aligned_ids, aligned_lps = align_response_topk_tensors(
                raw_ids, raw_lps, out["response_mask"]
            )
            out["rollout_topk_ids"] = aligned_ids
            out["rollout_topk_log_probs"] = aligned_lps
        return out

    _wrapped_as_dict._sc_topk_patched = True
    _wrapped_as_dict._sc_orig_as_dict = orig_as_dict
    output_cls.as_dict = _wrapped_as_dict
    return True


def _patch_padding_template() -> bool:
    try:
        from verl.trainer.ppo import padding_utils
    except Exception:
        return False

    orig_fn = getattr(padding_utils, "construct_minimal_padding_template", None)
    if orig_fn is None:
        return False
    if getattr(orig_fn, "_sc_topk_patched", False):
        return True

    @functools.wraps(orig_fn)
    def _wrapped_construct_minimal_padding_template(
        source_td: dict,
        source_tag: dict,
        eos_token_id: int,
    ) -> tuple[dict, dict]:
        template_sample, template_tag = orig_fn(source_td, source_tag, eos_token_id)
        src_ids = template_sample.get("rollout_topk_ids")
        if isinstance(src_ids, torch.Tensor) and src_ids.ndim >= 2:
            template_sample["rollout_topk_ids"] = torch.zeros(
                (1, *src_ids.shape[1:]), dtype=src_ids.dtype
            )
        src_lps = template_sample.get("rollout_topk_log_probs")
        if isinstance(src_lps, torch.Tensor) and src_lps.ndim >= 2:
            template_sample["rollout_topk_log_probs"] = torch.full(
                (1, *src_lps.shape[1:]), float("-inf"), dtype=src_lps.dtype
            )
        return template_sample, template_tag

    _wrapped_construct_minimal_padding_template._sc_topk_patched = True
    _wrapped_construct_minimal_padding_template._sc_orig_fn = orig_fn
    padding_utils.construct_minimal_padding_template = _wrapped_construct_minimal_padding_template
    return True


def _patch_veomni_chunk_logprobs() -> bool:
    try:
        from veomni.models.loss_utils import chunk_logprobs as chunk_lp_mod
        from veomni.models.loss_utils import cross_entropy_loss as ce_loss_mod
    except Exception:
        return False

    orig_fn = getattr(ce_loss_mod, "chunk_logprobs_function", None)
    if orig_fn is None:
        return False
    if getattr(orig_fn, "_sc_topk_patched", False):
        return True

    @functools.wraps(orig_fn)
    def _wrapped_chunk_logprobs_function(
        hidden_states: torch.Tensor,
        weights: torch.Tensor,
        labels: torch.Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        shift_labels: torch.Tensor | None = None,
        temperature: float = 1.0,
        *,
        op=None,
        impl: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state: _EngineSCState | None = getattr(_THREAD_LOCAL, "sc_engine_state", None)
        if state is None or state.topk_ids_packed is None or state.topk_log_probs_packed is None:
            return orig_fn(
                hidden_states,
                weights,
                labels,
                chunk_size=chunk_size,
                ignore_index=ignore_index,
                shift_labels=shift_labels,
                temperature=temperature,
                op=op,
                impl=impl,
            )

        from veomni.distributed.parallel_state import get_parallel_state

        hidden_aligned, labels_shifted, _, needs_trailing_pad = chunk_lp_mod._prepare_causal_chunk_inputs(
            hidden_states,
            labels,
            shift_labels,
            sp_enabled=get_parallel_state().sp_enabled,
        )
        # Match labels_shifted shape (packed (1, local_T) or padded (B, S)) with top-K tensors.
        topk_ids = state.topk_ids_packed
        topk_lps = state.topk_log_probs_packed
        has_topk = state.has_topk_packed
        if has_topk is None:
            has_topk = torch.isfinite(topk_lps).any(dim=-1)
        if not state.use_remove_padding:
            if labels_shifted.ndim != 2 or state.seq_lengths is None:
                raise ValueError(
                    "Score centering padded layout requires 2D labels_shifted and seq_lengths; "
                    f"got labels_shifted.shape={tuple(labels_shifted.shape)}"
                )
            bsz, s_aligned = labels_shifted.shape
            s_full = s_aligned + (1 if needs_trailing_pad else 0)
            seq_lengths = state.seq_lengths.to(device=topk_ids.device, dtype=torch.int64)
            if seq_lengths.shape[0] != bsz or s_full != state.padded_seq_len:
                raise ValueError(
                    "Score centering padded layout mismatch: "
                    f"labels_shifted.shape={tuple(labels_shifted.shape)}, "
                    f"seq_lengths.shape={tuple(seq_lengths.shape)}, "
                    f"expected_padded_seq_len={state.padded_seq_len}, "
                    f"needs_trailing_pad={needs_trailing_pad}"
                )
            arange = torch.arange(s_full, device=topk_ids.device, dtype=torch.int64)
            valid_pos = arange < seq_lengths.unsqueeze(1)
            k_dim = topk_ids.shape[-1]
            padded_ids = topk_ids.new_zeros((bsz, s_full, k_dim))
            padded_lps = topk_lps.new_full((bsz, s_full, k_dim), float("-inf"))
            padded_has = has_topk.new_zeros((bsz, s_full))
            padded_ids[valid_pos] = topk_ids
            padded_lps[valid_pos] = topk_lps
            padded_has[valid_pos] = has_topk
            topk_ids, topk_lps, has_topk = padded_ids, padded_lps, padded_has
        elif labels_shifted.ndim == 2 and topk_ids.ndim == 2:
            topk_ids = topk_ids.unsqueeze(0)
            topk_lps = topk_lps.unsqueeze(0)
            has_topk = has_topk.unsqueeze(0)
        if needs_trailing_pad:
            topk_ids = topk_ids[..., :-1, :]
            topk_lps = topk_lps[..., :-1, :]
            has_topk = has_topk[..., :-1]

        log_probs, entropy, sc_term, rho, p_mass, q_mass = chunked_linear_score_centering(
            hidden_aligned,
            weights,
            labels_shifted,
            topk_ids,
            topk_lps,
            has_topk,
            temperature=temperature,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            rollout_is=state.rollout_is,
            rollout_is_threshold=state.rollout_is_threshold,
            eps=state.eps,
        )
        (
            log_probs,
            entropy,
            sc_term,
            rho,
            p_mass,
            q_mass,
        ) = chunk_lp_mod._pad_causal_chunk_outputs(
            (log_probs, entropy, sc_term, rho, p_mass, q_mass),
            needs_trailing_pad=needs_trailing_pad,
        )
        state.result = (sc_term, rho.detach(), p_mass.detach(), q_mass.detach())
        return log_probs, entropy

    _wrapped_chunk_logprobs_function._sc_topk_patched = True
    _wrapped_chunk_logprobs_function._sc_orig_fn = orig_fn
    ce_loss_mod.chunk_logprobs_function = _wrapped_chunk_logprobs_function
    chunk_lp_mod.chunk_logprobs_function = _wrapped_chunk_logprobs_function
    return True


def _extract_loss_fn_rollout_corr(loss_function: Any) -> tuple[str | None, str | float]:
    """Read ``(rollout_is, rollout_is_threshold)`` from a ``partial(ppo_loss, config=...)``."""
    keywords = getattr(loss_function, "keywords", None)
    if not isinstance(keywords, dict):
        return None, 2.0
    cfg = keywords.get("config")
    rc = _cfg_get(_cfg_get(cfg, "policy_loss", None), "rollout_correction", None)
    return _cfg_get(rc, "rollout_is", None), _cfg_get(rc, "rollout_is_threshold", 2.0)


def _loss_function_is_score_centering(loss_function: Any) -> bool:
    keywords = getattr(loss_function, "keywords", None)
    if not isinstance(keywords, dict):
        return False
    cfg = keywords.get("config")
    return _cfg_get(_cfg_get(cfg, "policy_loss", None), "loss_mode", None) == "score_centering"


def _patch_engine_lm_head() -> bool:
    try:
        from verl.workers.engine.fsdp import transformer_impl as fsdp_ti
    except Exception:
        return False

    engine_cls = getattr(fsdp_ti, "FSDPEngineWithLMHead", None)
    if engine_cls is None:
        return False

    orig_forward_step = getattr(engine_cls, "forward_step", None)
    orig_prepare_inputs = getattr(engine_cls, "prepare_model_inputs", None)
    orig_prepare_outputs = getattr(engine_cls, "prepare_model_outputs", None)
    if orig_forward_step is None or orig_prepare_inputs is None or orig_prepare_outputs is None:
        return False
    if getattr(orig_forward_step, "_sc_topk_patched", False):
        return True

    @functools.wraps(orig_forward_step)
    def _wrapped_forward_step(self, micro_batch, loss_function, forward_only):
        should_activate = (
            (not forward_only)
            and _loss_function_is_score_centering(loss_function)
            and ("rollout_topk_ids" in micro_batch.keys())
            and ("rollout_topk_log_probs" in micro_batch.keys())
        )
        if not should_activate:
            return orig_forward_step(self, micro_batch, loss_function, forward_only)

        rollout_is, rollout_is_threshold = _extract_loss_fn_rollout_corr(loss_function)
        prev_state = getattr(_THREAD_LOCAL, "sc_engine_state", None)
        _THREAD_LOCAL.sc_engine_state = _EngineSCState(
            rollout_is=rollout_is,
            rollout_is_threshold=rollout_is_threshold,
            eps=DEFAULT_SCORE_CENTERING_EPS,
        )
        try:
            loss, out = orig_forward_step(self, micro_batch, loss_function, forward_only)
            model_out = out.get("model_output") if isinstance(out, dict) else None
            if isinstance(model_out, dict):
                for sc_key in ("sc_correction", "sc_tail_ratio", "sc_head_mass_p", "sc_head_mass_q"):
                    model_out.pop(sc_key, None)
            return loss, out
        finally:
            _THREAD_LOCAL.sc_engine_state = prev_state

    @functools.wraps(orig_prepare_inputs)
    def _wrapped_prepare_inputs(self, micro_batch):
        model_inputs, output_args = orig_prepare_inputs(self, micro_batch)
        state: _EngineSCState | None = getattr(_THREAD_LOCAL, "sc_engine_state", None)
        if state is not None and "rollout_topk_ids" in micro_batch.keys():
            from verl.utils import tensordict_utils as tu

            use_remove_padding = bool(
                tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
            )
            pad_size = int(output_args.get("pad_size", 0))
            topk_ids_packed, topk_lps_packed, has_topk_packed = pack_response_topk_to_rmpad(
                micro_batch,
                pad_size=pad_size,
                use_ulysses_sp=use_remove_padding and bool(getattr(self, "use_ulysses_sp", False)),
            )
            state.use_remove_padding = use_remove_padding
            state.topk_ids_packed = topk_ids_packed
            state.topk_log_probs_packed = topk_lps_packed
            state.has_topk_packed = has_topk_packed
            if not use_remove_padding:
                input_ids = micro_batch["input_ids"]
                state.seq_lengths = (
                    input_ids.offsets().diff().to(device=topk_ids_packed.device, dtype=torch.int64)
                    if input_ids.is_nested
                    else torch.full(
                        (input_ids.shape[0],),
                        input_ids.shape[1],
                        device=topk_ids_packed.device,
                        dtype=torch.int64,
                    )
                )
                state.padded_seq_len = int(model_inputs["input_ids"].shape[1])
            else:
                state.seq_lengths = None
                state.padded_seq_len = 0
        return model_inputs, output_args

    @functools.wraps(orig_prepare_outputs)
    def _wrapped_prepare_outputs(self, output, output_args, micro_batch, logits_processor_func):
        model_output = orig_prepare_outputs(self, output, output_args, micro_batch, logits_processor_func)
        state: _EngineSCState | None = getattr(_THREAD_LOCAL, "sc_engine_state", None)
        if state is None:
            return model_output

        input_ids = micro_batch["input_ids"]
        cu_seqlens = input_ids.offsets()
        pad_size = int(output_args.get("pad_size", 0))

        if state.result is not None:
            from verl.utils import tensordict_utils as tu

            use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
            sc_term, rho, p_mass, q_mass = state.result
            state.result = None
            if use_remove_padding:
                sc_1d = self._gather_and_unpad_packed(sc_term.squeeze(0), pad_size)
                rho_1d = self._gather_and_unpad_packed(rho.squeeze(0), pad_size)
                pmass_1d = self._gather_and_unpad_packed(p_mass.squeeze(0), pad_size)
                qmass_1d = self._gather_and_unpad_packed(q_mass.squeeze(0), pad_size)
            else:
                seq_lengths = cu_seqlens.diff()
                arange = torch.arange(sc_term.shape[1], device=sc_term.device)
                mask = arange < seq_lengths.unsqueeze(1)
                sc_1d = sc_term[mask]
                rho_1d = rho[mask]
                pmass_1d = p_mass[mask]
                qmass_1d = q_mass[mask]
        elif getattr(output, "logits", None) is not None and state.topk_ids_packed is not None:
            from torch.distributed.tensor import DTensor
            from verl.utils import tensordict_utils as tu

            use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
            logits = output.logits
            if isinstance(logits, DTensor):
                logits = logits.full_tensor()
            temp_is_one = bool(output_args.get("temperature_is_one", False))
            if use_remove_padding:
                logits_rmpad = logits.squeeze(0)
                if not temp_is_one:
                    logits_rmpad = logits_rmpad / output_args["temperature_rmpad"].unsqueeze(-1)
            else:
                if not temp_is_one:
                    logits = logits / output_args["temperature"].unsqueeze(-1).unsqueeze(-1)
                seq_lengths = cu_seqlens.diff()
                starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                logits_jagged = torch.nested.narrow(logits, 1, starts, seq_lengths, layout=torch.jagged)
                logits_rmpad = torch.cat([t for t in logits_jagged.unbind()], dim=0)

            sc_term, rho, p_mass, q_mass = compute_score_centering_term_from_logits(
                logits_rmpad,
                state.topk_ids_packed,
                state.topk_log_probs_packed,
                valid_mask=state.has_topk_packed,
                rollout_is=state.rollout_is,
                rollout_is_threshold=state.rollout_is_threshold,
                eps=state.eps,
            )
            sc_1d = self._gather_and_unpad_packed(sc_term, pad_size) if use_remove_padding else sc_term
            rho_1d = self._gather_and_unpad_packed(rho, pad_size) if use_remove_padding else rho
            pmass_1d = self._gather_and_unpad_packed(p_mass, pad_size) if use_remove_padding else p_mass
            qmass_1d = self._gather_and_unpad_packed(q_mass, pad_size) if use_remove_padding else q_mass
        else:
            return model_output

        model_output["sc_correction"] = torch.nested.nested_tensor_from_jagged(sc_1d, cu_seqlens)
        model_output["sc_tail_ratio"] = torch.nested.nested_tensor_from_jagged(rho_1d, cu_seqlens)
        model_output["sc_head_mass_p"] = torch.nested.nested_tensor_from_jagged(pmass_1d, cu_seqlens)
        model_output["sc_head_mass_q"] = torch.nested.nested_tensor_from_jagged(qmass_1d, cu_seqlens)
        return model_output

    _wrapped_forward_step._sc_topk_patched = True
    _wrapped_forward_step._sc_orig_fn = orig_forward_step
    _wrapped_prepare_inputs._sc_topk_patched = True
    _wrapped_prepare_inputs._sc_orig_fn = orig_prepare_inputs
    _wrapped_prepare_outputs._sc_topk_patched = True
    _wrapped_prepare_outputs._sc_orig_fn = orig_prepare_outputs

    engine_cls.forward_step = _wrapped_forward_step
    engine_cls.prepare_model_inputs = _wrapped_prepare_inputs
    engine_cls.prepare_model_outputs = _wrapped_prepare_outputs
    return True


def _patch_ppo_loss() -> bool:
    try:
        from verl.workers.utils import losses as verl_losses
        from verl.workers.utils.padding import no_padding_2_padding
    except Exception:
        return False

    orig_ppo_loss = getattr(verl_losses, "ppo_loss", None)
    if orig_ppo_loss is None:
        return False
    if getattr(orig_ppo_loss, "_sc_topk_patched", False):
        _rebind_ppo_loss_callers(orig_ppo_loss)
        return True

    @functools.wraps(orig_ppo_loss)
    def _wrapped_ppo_loss(config, model_output, data, dp_group=None):
        loss_mode = _cfg_get(_cfg_get(config, "policy_loss", None), "loss_mode", "vanilla")
        if loss_mode != "score_centering":
            return orig_ppo_loss(config, model_output, data, dp_group=dp_group)

        sc_raw = model_output.get("sc_correction", None)
        if sc_raw is None:
            return orig_ppo_loss(config, model_output, data, dp_group=dp_group)

        sc_padded = no_padding_2_padding(sc_raw, data)
        aux: dict[str, torch.Tensor] = {}
        for key in ("sc_tail_ratio", "sc_head_mass_p", "sc_head_mass_q"):
            val = model_output.get(key, None)
            if val is not None:
                aux[key] = no_padding_2_padding(val, data)

        prev_inputs = getattr(_THREAD_LOCAL, "sc_loss_inputs", None)
        _THREAD_LOCAL.sc_loss_inputs = _LossSCInputs(sc_correction=sc_padded, aux_metrics=aux)
        try:
            return orig_ppo_loss(config, model_output, data, dp_group=dp_group)
        finally:
            _THREAD_LOCAL.sc_loss_inputs = prev_inputs

    _wrapped_ppo_loss._sc_topk_patched = True
    _wrapped_ppo_loss._sc_orig_ppo_loss = orig_ppo_loss
    verl_losses.ppo_loss = _wrapped_ppo_loss
    _rebind_ppo_loss_callers(_wrapped_ppo_loss)
    return True


def _rebind_ppo_loss_callers(wrapped_ppo_loss: Any) -> None:
    try:
        from verl.workers import engine_workers

        if hasattr(engine_workers, "ppo_loss"):
            engine_workers.ppo_loss = wrapped_ppo_loss
    except Exception:
        pass
    try:
        from verl.trainer.distillation import losses as distill_losses

        if hasattr(distill_losses, "ppo_loss"):
            distill_losses.ppo_loss = wrapped_ppo_loss
    except Exception:
        pass


def install_score_centering_verl_hooks() -> dict[str, bool]:
    """Install all idempotent, config-gated Score Centering hooks into VeRL 0.9.1 + VeOmni."""
    return {
        "policy_loss_registered": _register_verl_policy_loss(),
        "vllm_logprobs_processor_patched": _patch_vllm_logprobs_processor(),
        "vllm_server_patched": _patch_vllm_server_topk_capture(),
        "agent_loop_compute_score_patched": _patch_agent_loop_compute_score(),
        "agent_loop_output_patched": _patch_agent_loop_output(),
        "padding_template_patched": _patch_padding_template(),
        "veomni_chunk_logprobs_patched": _patch_veomni_chunk_logprobs(),
        "engine_lm_head_patched": _patch_engine_lm_head(),
        "ppo_loss_patched": _patch_ppo_loss(),
    }


install_score_centering_verl_hooks()

__all__ = [
    "DEFAULT_SCORE_CENTERING_EPS",
    "DEFAULT_SCORE_CENTERING_TOPK",
    "align_response_topk_tensors",
    "chunked_linear_score_centering",
    "compute_policy_loss_score_centering",
    "compute_score_centering_term_from_logits",
    "compute_score_centering_weights",
    "evaluate_is_weight_fn",
    "extract_vllm_output_topk_logprobs",
    "get_score_centering_topk",
    "install_score_centering_verl_hooks",
    "pack_response_topk_to_rmpad",
    "score_centering_loss_from_logits",
]
