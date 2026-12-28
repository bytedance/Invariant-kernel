# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared VeRL selected-logprob autograd/monkeypatch scaffolding across models."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import sys
from typing import Any

import torch

_VERL_FUNCTIONAL_MODULE = "verl.utils.torch_functional"
import torch.utils.checkpoint

_VERL_LOGPROB_MODULES = (
    "verl.workers.engine.fsdp.transformer_impl",
    "verl.workers.engine.automodel.transformer_impl",
)
_TEMPERED_LOGPROB_CHUNK_SIZE = 2048


def load_selected_logprob_logits_vjp() -> Callable[..., torch.Tensor]:
    """Lazily load the shared CUDA selected-logprob logits VJP kernel."""
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp,
    )

    return selected_logprob_logits_vjp


def load_selected_logprob_logits_vjp_fast() -> Callable[..., torch.Tensor]:
    """Lazily load the general-vocab 2-pass online Triton selected-logprob VJP kernel."""
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp_fast,
    )

    return selected_logprob_logits_vjp_fast


def load_selected_logprob_first_order_vjp() -> Callable[..., torch.Tensor]:
    """Lazily load the shared CUDA selected-logprob first-order probability VJP kernel."""
    from invariant_kernel.kernels.common.logprob.selected_backward import (
        selected_logprob_first_order_vjp,
    )

    return selected_logprob_first_order_vjp


def save_selected_logprobs_ctx(
    ctx: Any,
    logits: torch.Tensor,
    flat_labels: torch.Tensor,
) -> None:
    """Record ``(logits, flat_labels)`` and shape/dtype metadata on an autograd ctx."""
    ctx.save_for_backward(logits, flat_labels)
    ctx.logits_shape = logits.shape
    ctx.logits_dtype = logits.dtype


def masked_vocab_entropy_from_logits(
    logits: torch.Tensor,
    *,
    vocab_size: int,
    original_entropy: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute entropy without ``0 * -inf`` NaNs on suppressed vocabulary entries."""
    if logits.shape[-1] == vocab_size or original_entropy is None:
        probabilities = torch.softmax(logits, dim=-1)
        finite_operand = logits.masked_fill(torch.isneginf(logits), 0.0)
        return torch.logsumexp(logits, dim=-1) - (probabilities * finite_operand).sum(-1)
    return original_entropy(logits)


def selected_logprobs_scatter_vjp(
    probabilities: torch.Tensor,
    flat_labels: torch.Tensor,
    grad_selected: torch.Tensor,
    logits_shape: tuple[int, ...],
    logits_dtype: torch.dtype,
) -> tuple[torch.Tensor, None]:
    """Differentiable reference VJP for selected log-probabilities."""
    grad_logits = -probabilities * grad_selected[:, None]
    grad_logits.scatter_add_(
        1,
        flat_labels[:, None],
        grad_selected[:, None],
    )
    return grad_logits.view(logits_shape).to(logits_dtype), None


def qwen_selected_logprobs_backward(
    ctx: Any,
    grad_output: torch.Tensor,
    *,
    vocab_size: int,
    logits_vjp_loader: Callable[[], Callable[..., torch.Tensor]],
    first_order_vjp_loader: Callable[[], Callable[..., torch.Tensor]],
) -> tuple[torch.Tensor | None, None]:
    """Shared Qwen3.5 / Qwen3.8 first-order CUDA VJP + higher-order differentiable fallback."""
    logits, flat_labels = ctx.saved_tensors
    logits_shape = getattr(ctx, "logits_shape", logits.shape)
    logits_dtype = getattr(ctx, "logits_dtype", logits.dtype)
    flat_labels_1d = flat_labels.reshape(-1)
    grad_selected = grad_output.reshape(-1).float()
    need_higher_order = torch.is_grad_enabled() and (
        logits.requires_grad or grad_output.requires_grad
    )
    if (
        logits.is_cuda
        and logits.shape[-1] == vocab_size
        and not need_higher_order
        and not torch.compiler.is_compiling()
    ):
        gradient = logits_vjp_loader()(
            logits.reshape(-1, logits.shape[-1]),
            flat_labels_1d,
            grad_selected,
        )
        return gradient.view(logits_shape), None

    probabilities = torch.nn.functional.softmax(
        logits.reshape(-1, logits.shape[-1]).to(torch.float32), dim=-1
    )
    if (
        logits.is_cuda
        and logits.shape[-1] == vocab_size
        and not need_higher_order
    ):
        gradient = first_order_vjp_loader()(
            probabilities,
            flat_labels_1d,
            grad_selected,
            logits_dtype,
        )
        return gradient.view(logits_shape), None

    return selected_logprobs_scatter_vjp(
        probabilities,
        flat_labels_1d,
        grad_selected,
        logits_shape,
        logits_dtype,
    )


def _tempered_logprobs_chunked(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: torch.Tensor,
    *,
    vocab_size: int,
    autograd_cls: type[torch.autograd.Function],
    chunk_size: int = _TEMPERED_LOGPROB_CHUNK_SIZE,
) -> torch.Tensor:
    """Compute chunked tempered selected log-probabilities without full ``(T, V)`` FP32 materialization.

    Preserves the input logits dtype rounding (e.g. BF16) after FP32 division,
    matching vLLM 0.35.0 ``_temperature_kernel`` while matching VeRL 0.10.0's
    2048-row checkpointed memory bound.
    """
    lead_shape = logits.shape[:-1]
    total_rows = int(logits.numel() // vocab_size)
    if total_rows == 0:
        return logits.new_empty(lead_shape, dtype=torch.float32)
    flat_logits = logits.reshape(total_rows, vocab_size)
    flat_labels = labels.reshape(total_rows)
    flat_temp = torch.broadcast_to(
        temperature.to(device=logits.device), lead_shape
    ).reshape(total_rows)
    safe_temp = torch.where(flat_temp < 1e-5, 1.0, flat_temp.float())
    use_ckpt = torch.is_grad_enabled() and flat_logits.requires_grad

    def _chunk_fn(
        chunk_logits: torch.Tensor,
        chunk_labels: torch.Tensor,
        chunk_temp: torch.Tensor,
    ) -> torch.Tensor:
        scaled = (chunk_logits.float() / chunk_temp.unsqueeze(-1)).to(chunk_logits.dtype)
        return autograd_cls.apply(scaled, chunk_labels)

    chunks: list[torch.Tensor] = []
    for start in range(0, total_rows, chunk_size):
        stop = min(start + chunk_size, total_rows)
        cl = flat_logits[start:stop]
        cy = flat_labels[start:stop]
        ct = safe_temp[start:stop]
        if use_ckpt:
            chunks.append(
                torch.utils.checkpoint.checkpoint(
                    _chunk_fn, cl, cy, ct, use_reentrant=False
                )
            )
        else:
            chunks.append(_chunk_fn(cl, cy, ct))
    result = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    return result.view(lead_shape)


def dispatch_logprobs_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    inplace_backward: bool,
    *,
    vocab_size: int,
    autograd_cls: type[torch.autograd.Function],
    original_logprobs: Callable[..., torch.Tensor] | None,
    batch_invariant: bool = False,
    temperature: torch.Tensor | None = None,
) -> torch.Tensor:
    """Route matching CUDA BF16/FP32 logits to ``autograd_cls``; forward others to VeRL."""
    if (
        logits.is_cuda
        and logits.shape[-1] == vocab_size
        and logits.dtype in (torch.bfloat16, torch.float32)
    ):
        if batch_invariant and temperature is not None:
            return _tempered_logprobs_chunked(
                logits,
                labels,
                temperature,
                vocab_size=vocab_size,
                autograd_cls=autograd_cls,
            )
        return autograd_cls.apply(logits, labels)
    if original_logprobs is None:
        raise RuntimeError("VeRL original selected-logprob callable was not retained")
    if batch_invariant:
        return original_logprobs(
            logits,
            labels,
            inplace_backward=inplace_backward,
            batch_invariant=batch_invariant,
            temperature=temperature,
        )
    return original_logprobs(
        logits,
        labels,
        inplace_backward=inplace_backward,
    )


def install_verl_logprob_hooks(
    *,
    provider_loader: Callable[[], Any],
    wrapper: Callable[..., torch.Tensor],
    strict: bool,
    strict_error: str,
    get_original_logprobs: Callable[[], Callable[..., torch.Tensor] | None],
    set_original_logprobs: Callable[[Callable[..., torch.Tensor]], None],
    entropy_wrapper: Callable[..., torch.Tensor] | None = None,
    get_original_entropy: Callable[[], Callable[..., torch.Tensor] | None] | None = None,
    set_original_entropy: Callable[[Callable[..., torch.Tensor]], None] | None = None,
) -> dict[str, int]:
    """Install a model's selected-logprob (and optional entropy) hook into VeRL."""
    try:
        provider_loader()
        verl_functional = importlib.import_module(_VERL_FUNCTIONAL_MODULE)
    except ImportError as exc:
        if strict:
            raise RuntimeError(strict_error) from exc
        return {
            "installed_logprob_callables": 0,
            "already_installed_logprob_callables": 0,
        }

    if (
        entropy_wrapper is not None
        and get_original_entropy is not None
        and set_original_entropy is not None
        and verl_functional.entropy_from_logits is not entropy_wrapper
    ):
        if get_original_entropy() is None:
            set_original_entropy(verl_functional.entropy_from_logits)
        verl_functional.entropy_from_logits = entropy_wrapper

    if verl_functional.logprobs_from_logits is wrapper:
        return {
            "installed_logprob_callables": 0,
            "already_installed_logprob_callables": 1,
        }
    if get_original_logprobs() is None:
        set_original_logprobs(verl_functional.logprobs_from_logits)
    verl_functional.logprobs_from_logits = wrapper
    installed = 1
    for module_name in _VERL_LOGPROB_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "logprobs_from_logits"):
            module.logprobs_from_logits = wrapper
            installed += 1
    return {
        "installed_logprob_callables": installed,
        "already_installed_logprob_callables": 0,
    }


def selected_logprobs_sm100(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    vocab_size: int,
    error_prefix: str,
    max_contiguous_4: bool = True,
    scalar_topk: bool = True,
    split_max_rows: int | None = None,
) -> torch.Tensor:
    """Return one FP32 selected-token log-probability per row via SM100 Triton kernel."""
    from invariant_kernel.kernels.common.logprob.dispatch import (
        sm100_selected_logprobs,
    )
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        DEFAULT_SPLIT_MAX_ROWS,
    )

    return sm100_selected_logprobs(
        logits,
        token_ids,
        vocab_size=vocab_size,
        error_prefix=error_prefix,
        max_contiguous_4=max_contiguous_4,
        scalar_topk=scalar_topk,
        split_max_rows=DEFAULT_SPLIT_MAX_ROWS if split_max_rows is None else split_max_rows,
    )


def make_selected_logprobs_autograd(
    *,
    provider_loader: Callable[[], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    vocab_size: int,
    module_name: str | None = None,
    logits_vjp_loader: Callable[[], Callable[..., torch.Tensor]] = load_selected_logprob_logits_vjp,
) -> type[torch.autograd.Function]:
    """Create a ``torch.autograd.Function`` wrapping a 0-ULP selected-logprob forward & VJP."""

    class _InvariantSelectedLogprobs(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            logits: torch.Tensor,
            labels: torch.Tensor,
        ) -> torch.Tensor:
            selected = provider_loader()(logits.detach(), labels)
            save_selected_logprobs_ctx(
                ctx, logits, labels if labels.dtype is torch.int64 else labels.long()
            )
            return selected

        @staticmethod
        def backward(
            ctx: Any,
            grad_output: torch.Tensor,
        ) -> tuple[torch.Tensor | None, None]:
            return qwen_selected_logprobs_backward(
                ctx,
                grad_output,
                vocab_size=vocab_size,
                logits_vjp_loader=logits_vjp_loader,
                first_order_vjp_loader=load_selected_logprob_first_order_vjp,
            )

    if module_name is not None:
        _InvariantSelectedLogprobs.__module__ = module_name
    _InvariantSelectedLogprobs.__qualname__ = "_InvariantSelectedLogprobs"
    return _InvariantSelectedLogprobs


def make_full_log_softmax_selected_autograd(
    *,
    module_name: str,
    provider_attr: str,
    suppress_token_ids: tuple[int, ...] = (),
) -> type[torch.autograd.Function]:
    """Create an autograd ``Function`` over a full log-softmax provider with suppressed IDs."""

    class _InvariantSelectedLogprobs(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            logits: torch.Tensor,
            labels: torch.Tensor,
        ) -> torch.Tensor:
            flat_labels = labels.reshape(-1).long()
            log_softmax_fn = getattr(sys.modules[module_name], provider_attr)()
            logprobs = log_softmax_fn(
                logits.float(),
                dim=-1,
                suppress_token_ids=suppress_token_ids,
            )
            flat_logprobs = logprobs.reshape(-1, logprobs.shape[-1])
            selected = flat_logprobs.gather(1, flat_labels[:, None]).squeeze(1)
            save_selected_logprobs_ctx(ctx, logits, flat_labels)
            return selected.view(labels.shape)

        @staticmethod
        def backward(
            ctx: Any,
            grad_output: torch.Tensor,
        ) -> tuple[torch.Tensor | None, None]:
            logits, flat_labels = ctx.saved_tensors
            log_softmax_fn = getattr(sys.modules[module_name], provider_attr)()
            logprobs = log_softmax_fn(
                logits.float(),
                dim=-1,
                suppress_token_ids=suppress_token_ids,
            )
            probabilities = logprobs.exp().reshape(-1, logprobs.shape[-1])
            grad_selected = grad_output.reshape(-1).float()
            return selected_logprobs_scatter_vjp(
                probabilities,
                flat_labels,
                grad_selected,
                ctx.logits_shape,
                ctx.logits_dtype,
            )

    _InvariantSelectedLogprobs.__module__ = module_name
    _InvariantSelectedLogprobs.__qualname__ = "_InvariantSelectedLogprobs"
    return _InvariantSelectedLogprobs


def make_verl_logprob_wrapper(
    *,
    module_name: str,
    vocab_size: int,
    autograd_cls: type[torch.autograd.Function],
    fn_name: str | None = None,
) -> Callable[..., torch.Tensor]:
    """Build a VeRL ``logprobs_from_logits`` wrapper reading ``module._ORIGINAL_LOGPROBS``."""

    def _logprobs_from_logits(
        logits: torch.Tensor,
        labels: torch.Tensor,
        inplace_backward: bool = True,
        batch_invariant: bool = False,
        temperature: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return dispatch_logprobs_from_logits(
            logits,
            labels,
            inplace_backward,
            vocab_size=vocab_size,
            autograd_cls=autograd_cls,
            original_logprobs=sys.modules[module_name]._ORIGINAL_LOGPROBS,
            batch_invariant=batch_invariant,
            temperature=temperature,
        )

    _logprobs_from_logits.__module__ = module_name
    if fn_name is not None:
        _logprobs_from_logits.__name__ = fn_name
        _logprobs_from_logits.__qualname__ = fn_name
    return _logprobs_from_logits


def make_verl_entropy_wrapper(
    *,
    module_name: str,
    vocab_size: int,
    fn_name: str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a VeRL ``entropy_from_logits`` wrapper reading ``module._ORIGINAL_ENTROPY``."""

    def _entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
        return masked_vocab_entropy_from_logits(
            logits,
            vocab_size=vocab_size,
            original_entropy=sys.modules[module_name]._ORIGINAL_ENTROPY,
        )

    _entropy_from_logits.__module__ = module_name
    if fn_name is not None:
        _entropy_from_logits.__name__ = fn_name
        _entropy_from_logits.__qualname__ = fn_name
    return _entropy_from_logits


def build_verl_logprob_adapter(
    *,
    module_name: str,
    model_slug: str,
    vocab_size: int,
    provider_loader: Callable[[], Any],
    strict_error: str,
    include_entropy: bool = False,
    autograd_cls: type[torch.autograd.Function] | None = None,
    logits_vjp_loader: Callable[[], Callable[..., torch.Tensor]] = load_selected_logprob_logits_vjp,
    installer_doc: str | None = None,
) -> tuple[
    type[torch.autograd.Function],
    Callable[..., torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor] | None,
    Callable[..., dict[str, int]],
]:
    """Construct ``(autograd_cls, logprobs_wrapper, entropy_wrapper, install_fn)`` for a model."""
    resolved_autograd = (
        autograd_cls
        if autograd_cls is not None
        else make_selected_logprobs_autograd(
            provider_loader=provider_loader,
            vocab_size=vocab_size,
            module_name=module_name,
            logits_vjp_loader=logits_vjp_loader,
        )
    )
    wrapper = make_verl_logprob_wrapper(
        module_name=module_name,
        vocab_size=vocab_size,
        autograd_cls=resolved_autograd,
        fn_name=f"_{model_slug}_logprobs_from_logits",
    )
    entropy_wrapper = (
        make_verl_entropy_wrapper(
            module_name=module_name,
            vocab_size=vocab_size,
            fn_name=f"_{model_slug}_entropy_from_logits",
        )
        if include_entropy
        else None
    )

    def _install(*, strict: bool = False) -> dict[str, int]:
        return install_module_verl_logprob_hooks(
            module_name,
            provider_loader=provider_loader,
            wrapper=wrapper,
            strict=strict,
            strict_error=strict_error,
            entropy_wrapper=entropy_wrapper,
        )

    install_name = f"install_{model_slug}_invariant_logprobs"
    _install.__module__ = module_name
    _install.__name__ = install_name
    _install.__qualname__ = install_name
    if installer_doc is not None:
        _install.__doc__ = installer_doc
    return resolved_autograd, wrapper, entropy_wrapper, _install


def install_module_verl_logprob_hooks(
    module_name: str,
    *,
    provider_loader: Callable[[], Any],
    wrapper: Callable[..., torch.Tensor],
    strict: bool,
    strict_error: str,
    entropy_wrapper: Callable[..., torch.Tensor] | None = None,
) -> dict[str, int]:
    """Install VeRL logprob hooks storing retained callables on ``sys.modules[module_name]``."""
    module = sys.modules[module_name]
    return install_verl_logprob_hooks(
        provider_loader=provider_loader,
        wrapper=wrapper,
        strict=strict,
        strict_error=strict_error,
        get_original_logprobs=lambda: module._ORIGINAL_LOGPROBS,
        set_original_logprobs=lambda fn: setattr(module, "_ORIGINAL_LOGPROBS", fn),
        entropy_wrapper=entropy_wrapper,
        get_original_entropy=(
            (lambda: module._ORIGINAL_ENTROPY) if entropy_wrapper is not None else None
        ),
        set_original_entropy=(
            (lambda fn: setattr(module, "_ORIGINAL_ENTROPY", fn))
            if entropy_wrapper is not None
            else None
        ),
    )


__all__ = [
    "build_verl_logprob_adapter",
    "dispatch_logprobs_from_logits",
    "install_module_verl_logprob_hooks",
    "install_verl_logprob_hooks",
    "load_selected_logprob_first_order_vjp",
    "load_selected_logprob_logits_vjp",
    "load_selected_logprob_logits_vjp_fast",
    "make_full_log_softmax_selected_autograd",
    "make_selected_logprobs_autograd",
    "make_verl_entropy_wrapper",
    "make_verl_logprob_wrapper",
    "masked_vocab_entropy_from_logits",
    "qwen_selected_logprobs_backward",
    "save_selected_logprobs_ctx",
    "selected_logprobs_scatter_vjp",
    "selected_logprobs_sm100",
]
