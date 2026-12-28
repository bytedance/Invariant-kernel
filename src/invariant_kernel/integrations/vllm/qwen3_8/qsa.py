# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed vLLM binding for single-GPU P/D-invariant Qwen3.8 QSA."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch


_VLLM_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"
_EXPECTED_NATIVE_QSA_SHA256 = (
    "faa8d358c79745f304edd363e4da21992e4cf015a22316b14980500bd199a0ad"
)
_V32_NATIVE_QSA_SHA256 = (
    "6a41ab3e8af9f6579dd64c7c5b08364f2df558061a1d2a57cef74cb5c2ea18bb"
)
_V35_NATIVE_QSA_SHA256 = (
    "a19bb9a9f68300b613a7a8097857ab96a2f07e0da3539f81fb583a9374213069"
)
_V32_PLUS_NATIVE_QSA_SHA256S = frozenset(
    {
        _V32_NATIVE_QSA_SHA256,
        _V35_NATIVE_QSA_SHA256,
    }
)
_EXPECTED_NATIVE_QSA_SHA256S = frozenset(
    {
        _EXPECTED_NATIVE_QSA_SHA256,
        *_V32_PLUS_NATIVE_QSA_SHA256S,
    }
)
_V32_NATIVE_INDEXER_SHA256 = (
    "4d09eb2f409e7cd71c7849c4f3bdd71d722bce6feaccb558f7ae67ac2d489a2b"
)
_V35_NATIVE_INDEXER_SHA256 = (
    "f964ed5091f916ea3a8d3652db4b4c92f69d300f6a033408284e742a034c8679"
)
_V32_PLUS_NATIVE_INDEXER_SHA256S = frozenset(
    {
        _V32_NATIVE_INDEXER_SHA256,
        _V35_NATIVE_INDEXER_SHA256,
    }
)
_INSTALLED = False
_INSTALLED_V32 = False
_NATIVE_SELECTOR: Any | None = None
_STABLE_SELECTOR_IMPL: Any | None = None
_NATIVE_ATTENTION: Any | None = None
_NATIVE_EXPAND: Any | None = None
_ORDERED_EXPAND_IMPL: Any | None = None
_FIXED_ATTENTION_IMPL: Any | None = None
_NATIVE_QSA_MODULE: Any | None = None
_NATIVE_INDEXER_MODULE: Any | None = None
_NATIVE_INDEXER_TOPK: Any | None = None
_STABLE_INDEXER_TOPK_IMPL: Any | None = None
_NATIVE_PREFILL_LOGITS: Any | None = None
_FIXED_PREFILL_LOGITS_IMPL: Any | None = None
_NATIVE_DECODE_SELECT: Any | None = None
_GUARDED_DECODE_SELECT_IMPL: Any | None = None
_ORIG_V32_RUN_QSA: Any | None = None
_V32_QSA_OP_REGISTERED = False
_LOCK_VERIFIED = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_projection_gemm_lock() -> None:
    """Require the complete vLLM SM100 GEMM lock, not environment hints alone."""

    if os.environ.get(_VLLM_INVARIANT_ENV) != "1":
        raise RuntimeError(
            f"Qwen3.8 invariant QSA requires {_VLLM_INVARIANT_ENV}=1"
        )
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8":
        raise RuntimeError(
            "Qwen3.8 invariant QSA requires the initialized SM100 cuBLAS lock"
        )
    if os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1":
        raise RuntimeError(
            "Qwen3.8 invariant QSA requires CUBLASLT_WORKSPACE_SIZE=1"
        )
    from vllm.model_executor.determinism import batch_invariant

    if not bool(getattr(batch_invariant, "_batch_invariant_MODE", False)):
        raise RuntimeError(
            "Qwen3.8 invariant QSA requires init_batch_invariance() before execution"
        )


def _ordered_expand(*args: Any, **kwargs: Any):
    global _LOCK_VERIFIED
    if not _LOCK_VERIFIED:
        _assert_projection_gemm_lock()
        _LOCK_VERIFIED = True
    if _ORDERED_EXPAND_IMPL is None or _NATIVE_QSA_MODULE is None:
        raise RuntimeError("Qwen3.8 ordered expansion implementation is unavailable")

    # Verification is a one-time lifecycle check. Subsequent calls bind the
    # implementation directly so the hot path has no extra Python frame.
    _NATIVE_QSA_MODULE.expand_qsa_block_indices_cuda = _ORDERED_EXPAND_IMPL
    return _ORDERED_EXPAND_IMPL(*args, **kwargs)


_ordered_expand._batch_invariant_qwen38_qsa_candidate = True


def _ordered_expand_v32(*args: Any, **kwargs: Any):
    global _LOCK_VERIFIED
    if not _LOCK_VERIFIED:
        _assert_projection_gemm_lock()
        _LOCK_VERIFIED = True
    if _ORDERED_EXPAND_IMPL is None or _NATIVE_INDEXER_MODULE is None:
        raise RuntimeError("Qwen3.8 v0.32 ordered expansion implementation is unavailable")

    _NATIVE_INDEXER_MODULE.expand_qsa_block_indices = _ORDERED_EXPAND_IMPL
    return _ORDERED_EXPAND_IMPL(*args, **kwargs)


_ordered_expand_v32._batch_invariant_qwen38_qsa_candidate = True


def _fixed_attention(*args: Any, **kwargs: Any):
    global _LOCK_VERIFIED
    if not _LOCK_VERIFIED:
        _assert_projection_gemm_lock()
        _LOCK_VERIFIED = True
    if _FIXED_ATTENTION_IMPL is None or _NATIVE_QSA_MODULE is None:
        raise RuntimeError("Qwen3.8 fixed attention implementation is unavailable")

    _NATIVE_QSA_MODULE.qsa_sparse_paged_attention = _FIXED_ATTENTION_IMPL
    return _FIXED_ATTENTION_IMPL(*args, **kwargs)


_fixed_attention._batch_invariant_qwen38_qsa_candidate = True


def _v32_stable_topk(
    logits: Any,
    visible_blocks: Any,
    token_topk: int,
    compress_ratio: int,
    block_indices: Any,
    topk_workspace: Any,
    *args: Any,
    **kwargs: Any,
) -> None:
    if _NATIVE_INDEXER_TOPK is None:
        raise RuntimeError("Qwen3.8 v0.32+ native indexer _topk is unavailable")
    _NATIVE_INDEXER_TOPK(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        topk_workspace,
        *args,
        **kwargs,
    )
    from invariant_kernel.kernels.qwen38.qsa.topk import (
        qwen38_qsa_resolve_cutoff_ties,
    )

    qwen38_qsa_resolve_cutoff_ties(logits, visible_blocks, block_indices)


_v32_stable_topk._batch_invariant_qwen38_qsa_candidate = True


def _v32_guarded_decode_select(
    q: Any,
    k_cache: Any,
    *args: Any,
    **kwargs: Any,
) -> None:
    import torch

    if q.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16:
        raise RuntimeError(
            "Qwen3.8 invariant QSA indexer decode requires BF16 Q and K cache; "
            f"got q={q.dtype}, k_cache={k_cache.dtype}"
        )
    if _NATIVE_DECODE_SELECT is None:
        raise RuntimeError("Qwen3.8 v0.32 native decode selector is unavailable")
    return _NATIVE_DECODE_SELECT(q, k_cache, *args, **kwargs)


_v32_guarded_decode_select._batch_invariant_qwen38_qsa_candidate = True


def _v32_fixed_prefill_logits(
    q: Any,
    k_cache: Any,
    page_table: Any,
    query_start_loc: Any,
    visible_blocks: Any,
    logits_workspace: Any,
    max_query_len: int,
    logits_width: int,
    query_offset: int,
    num_queries: int,
) -> Any:
    """Launch v0.32 prefill indexer logits with num_warps=2 for 0-ULP decode parity."""
    import torch
    import triton

    if q.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16:
        raise RuntimeError(
            "Qwen3.8 invariant QSA indexer prefill requires BF16 Q and K cache; "
            f"got q={q.dtype}, k_cache={k_cache.dtype}"
        )
    if _NATIVE_INDEXER_MODULE is None:
        raise RuntimeError("Qwen3.8 v0.32 native indexer module is unavailable")
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]
    assert logits_workspace.is_contiguous()
    assert logits_workspace.numel() >= num_queries * logits_width

    logits = logits_workspace[: num_queries * logits_width].view(
        num_queries, logits_width
    )
    tile_r, stages, num_warps = 64, 2, 2
    block_n = 64
    k_tiles = 16
    grid = (
        page_table.shape[0],
        triton.cdiv(min(num_queries, max_query_len), tile_r),
        triton.cdiv(logits_width, block_n * k_tiles),
    )
    _NATIVE_INDEXER_MODULE._qsa_mqa_paged_prefill_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        num_queries,
        query_offset,
        page_table.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        TILE_R=tile_r,
        BLOCK_N=block_n,
        K_TILES=k_tiles,
        STAGES=stages,
        num_warps=num_warps,
    )
    return logits


_v32_fixed_prefill_logits._batch_invariant_qwen38_qsa_candidate = True


def _v32_fixed_sparse_paged_attention(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    logical_indices: Any,
    block_table: Any,
    token_to_req: Any,
    use_prefill_config: bool = False,
    out: Any = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: Any = None,
    valid_counts: Any = None,
) -> Any:
    """vLLM 0.32+ QSA sparse attention wrapper: BF16-only, preserve trailing count & fuse 0-ULP gate."""
    del use_prefill_config
    import torch
    from invariant_kernel.kernels.qwen38.qsa.qsa import (
        qwen38_qsa_fixed_sparse_paged_attention,
    )

    if valid_counts is not None:
        raise RuntimeError(
            "Qwen3.8 invariant QSA sparse attention does not support HiSparse physical-index mode (valid_counts != None)"
        )
    if (
        k_scale is not None
        or v_scale is not None
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
    ):
        raise RuntimeError(
            "Qwen3.8 invariant QSA sparse attention requires BF16 KV cache without FP8 scales; "
            f"got k_cache={k_cache.dtype}, v_cache={v_cache.dtype}, "
            f"k_scale={k_scale!r}, v_scale={v_scale!r}"
        )

    return qwen38_qsa_fixed_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        output_gate=output_gate,
    )


_v32_fixed_sparse_paged_attention._batch_invariant_qwen38_qsa_candidate = True


def _qwen38_qsa_run_op(
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
    layer_name: str,
) -> None:
    """Opaque splitting op for Qwen3.8 vLLM 0.32 QSA indexer + KV update + sparse attention."""
    from vllm.forward_context import get_forward_context

    if _ORIG_V32_RUN_QSA is None:
        raise RuntimeError("Qwen3.8 v0.32 QSA _run_qsa owner is unavailable")
    layer = get_forward_context().no_compile_layers[layer_name]
    _ORIG_V32_RUN_QSA(
        layer,
        projected_qk,
        positions,
        query,
        key,
        value,
        output,
        output_gate,
        qkv,
    )


def _qwen38_qsa_run_fake(
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
    layer_name: str,
) -> None:
    del projected_qk, positions, query, key, value, output, output_gate, qkv, layer_name
    return None


def _v32_compiled_run_qsa(
    self: Any,
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
) -> None:
    torch.ops.vllm.qwen38_qsa_run(
        projected_qk,
        positions,
        query,
        key,
        value,
        output,
        output_gate,
        qkv,
        self.layer_name,
    )


_v32_compiled_run_qsa._batch_invariant_qwen38_qsa_candidate = True


def _install_v32_qsa_splitting_op() -> bool:
    """Register ``vllm::qwen38_qsa_run`` and bind ``Qwen4ExpQSAAttention._run_qsa``.

    Returns True only when both the ``vllm::qwen38_qsa_run`` custom op is registered
    and ``Qwen4ExpQSAAttention._run_qsa`` is patched onto ``_v32_compiled_run_qsa``.
    """
    global _ORIG_V32_RUN_QSA, _V32_QSA_OP_REGISTERED
    try:
        # Import model before nvidia.qsa to avoid vLLM 0.32's circular import.
        try:
            import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        except (ImportError, ModuleNotFoundError):
            pass
        from vllm.models.qwen4_exp.nvidia import qsa as native_qsa_owner
        from vllm.utils.torch_utils import direct_register_custom_op
    except (ImportError, ModuleNotFoundError):
        return False

    qsa_cls = getattr(native_qsa_owner, "Qwen4ExpQSAAttention", None)
    if qsa_cls is None or not hasattr(qsa_cls, "_run_qsa"):
        return False

    if not _V32_QSA_OP_REGISTERED and not hasattr(torch.ops.vllm, "qwen38_qsa_run"):
        direct_register_custom_op(
            op_name="qwen38_qsa_run",
            op_func=_qwen38_qsa_run_op,
            mutates_args=["output"],
            fake_impl=_qwen38_qsa_run_fake,
        )
    if not hasattr(torch.ops.vllm, "qwen38_qsa_run"):
        return False
    _V32_QSA_OP_REGISTERED = True

    if qsa_cls._run_qsa is not _v32_compiled_run_qsa:
        _ORIG_V32_RUN_QSA = qsa_cls._run_qsa
        qsa_cls._run_qsa = _v32_compiled_run_qsa

    # vLLM 0.35+ routes Blackwell prefill rows to FlashInfer qsa_sparse_paged_prefill
    # without checking VLLM_BATCH_INVARIANT, bypassing qsa_sparse_paged_attention.
    # Disable the FlashInfer prefill bypass so both prefill and decode execute our
    # 0-ULP fixed-order sparse attention path.
    def _disable_flashinfer_qsa(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return False

    _disable_flashinfer_qsa._batch_invariant_qwen38_qsa_candidate = True
    if hasattr(native_qsa_owner, "is_flashinfer_qsa_supported"):
        native_qsa_owner.is_flashinfer_qsa_supported = _disable_flashinfer_qsa
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa_flashinfer as native_qsa_fi

        if hasattr(native_qsa_fi, "is_flashinfer_qsa_supported"):
            native_qsa_fi.is_flashinfer_qsa_supported = _disable_flashinfer_qsa
    except (ImportError, ModuleNotFoundError):
        pass
    return qsa_cls._run_qsa is _v32_compiled_run_qsa and hasattr(torch.ops.vllm, "qwen38_qsa_run")


def _install_v32_qsa_candidate(native_qsa: Any) -> bool:
    global _INSTALLED, _INSTALLED_V32, _NATIVE_ATTENTION, _NATIVE_EXPAND
    global _ORDERED_EXPAND_IMPL, _FIXED_ATTENTION_IMPL, _NATIVE_QSA_MODULE
    global _NATIVE_INDEXER_MODULE, _NATIVE_INDEXER_TOPK, _STABLE_INDEXER_TOPK_IMPL
    global _NATIVE_PREFILL_LOGITS, _FIXED_PREFILL_LOGITS_IMPL
    global _NATIVE_DECODE_SELECT, _GUARDED_DECODE_SELECT_IMPL

    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as native_indexer

    indexer_path = Path(native_indexer.__file__).resolve()
    indexer_sha256 = _sha256(indexer_path)
    if indexer_sha256 not in _V32_PLUS_NATIVE_INDEXER_SHA256S:
        raise RuntimeError(
            "unsupported native Qwen3.8 QSA indexer source: "
            f"{indexer_path} has SHA-256 {indexer_sha256}, expected one of "
            f"{sorted(_V32_PLUS_NATIVE_INDEXER_SHA256S)}"
        )
    for attr in ("_topk", "_prefill_logits", "qsa_select_paged_decode", "expand_qsa_block_indices"):
        if not hasattr(native_indexer, attr):
            raise RuntimeError(f"native Qwen3.8 QSA indexer module lacks {attr}")
    if not hasattr(native_qsa, "qsa_sparse_paged_attention"):
        raise RuntimeError("native Qwen3.8 QSA module lacks qsa_sparse_paged_attention")

    current_attention = native_qsa.qsa_sparse_paged_attention
    current_topk = native_indexer._topk
    current_prefill = native_indexer._prefill_logits
    current_decode = native_indexer.qsa_select_paged_decode
    current_expand = native_indexer.expand_qsa_block_indices

    if _INSTALLED:
        split_ok = False
        try:
            from vllm.models.qwen4_exp.nvidia import qsa as _reentry_qsa_owner

            _reentry_cls = getattr(_reentry_qsa_owner, "Qwen4ExpQSAAttention", None)
            split_ok = bool(
                _reentry_cls is not None
                and getattr(_reentry_cls, "_run_qsa", None) is _v32_compiled_run_qsa
                and hasattr(torch.ops.vllm, "qwen38_qsa_run")
            )
        except (ImportError, ModuleNotFoundError, AttributeError):
            split_ok = False
        if (
            not _INSTALLED_V32
            or not split_ok
            or current_attention not in (_fixed_attention, _FIXED_ATTENTION_IMPL)
            or current_topk is not _STABLE_INDEXER_TOPK_IMPL
            or current_prefill is not _FIXED_PREFILL_LOGITS_IMPL
            or current_decode is not _GUARDED_DECODE_SELECT_IMPL
            or current_expand not in (_ordered_expand_v32, _ORDERED_EXPAND_IMPL)
            or _NATIVE_ATTENTION is None
            or _NATIVE_EXPAND is None
        ):
            raise RuntimeError("Qwen3.8 QSA candidate binding changed after install")
        return True

    for name, fn in (
        ("qsa_sparse_paged_attention", current_attention),
        ("qsa_indexer._topk", current_topk),
        ("qsa_indexer._prefill_logits", current_prefill),
        ("qsa_indexer.qsa_select_paged_decode", current_decode),
        ("qsa_indexer.expand_qsa_block_indices", current_expand),
    ):
        if getattr(fn, "_batch_invariant_qwen38_qsa_candidate", False):
            raise RuntimeError(f"unexpected pre-existing Qwen3.8 QSA patch on {name}")

    from invariant_kernel.kernels.qwen38.qsa import qsa as qsa_kernel
    from .qsa_selection import qwen38_qsa_v32_ordered_expand_block_indices

    # vLLM 0.32 changed the signature and split-tile striding of native
    # _qsa_sparse_paged_gqa_splitk_kernel; bind small-M to our 0-ULP kernels.
    qsa_kernel._NATIVE_PARTIAL_KERNEL = qsa_kernel._qwen38_qsa_split_paged_partial_kernel
    qsa_kernel._NATIVE_MERGE_KERNEL = qsa_kernel._qwen38_qsa_sequential_merge_kernel

    _NATIVE_QSA_MODULE = native_qsa
    _NATIVE_INDEXER_MODULE = native_indexer
    _NATIVE_ATTENTION = current_attention
    _NATIVE_EXPAND = current_expand
    _NATIVE_INDEXER_TOPK = current_topk
    _NATIVE_PREFILL_LOGITS = current_prefill
    _NATIVE_DECODE_SELECT = current_decode

    _STABLE_INDEXER_TOPK_IMPL = _v32_stable_topk
    _FIXED_PREFILL_LOGITS_IMPL = _v32_fixed_prefill_logits
    _GUARDED_DECODE_SELECT_IMPL = _v32_guarded_decode_select
    _ORDERED_EXPAND_IMPL = qwen38_qsa_v32_ordered_expand_block_indices
    _ORDERED_EXPAND_IMPL._batch_invariant_qwen38_qsa_candidate = True
    _FIXED_ATTENTION_IMPL = _v32_fixed_sparse_paged_attention

    native_indexer._topk = _STABLE_INDEXER_TOPK_IMPL
    native_indexer._prefill_logits = _FIXED_PREFILL_LOGITS_IMPL
    native_indexer.qsa_select_paged_decode = _GUARDED_DECODE_SELECT_IMPL
    native_indexer.expand_qsa_block_indices = _ordered_expand_v32
    native_qsa.qsa_sparse_paged_attention = _fixed_attention
    if not hasattr(native_qsa, "qwen38_qsa_fixed_route"):
        native_qsa.qwen38_qsa_fixed_route = qsa_kernel.qwen38_qsa_fixed_route
    try:
        # Import model before nvidia.qsa to avoid vLLM's circular import.
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        from vllm.models.qwen4_exp.nvidia import qsa as nvidia_qsa_mod
    except (ImportError, ModuleNotFoundError):
        nvidia_qsa_mod = None
    qsa_backend = getattr(nvidia_qsa_mod, "Qwen4ExpQSABackend", None)
    if qsa_backend is not None and hasattr(qsa_backend, "supports_batch_invariance"):
        qsa_backend.supports_batch_invariance = classmethod(lambda cls: True)
    # Qwen4ExpQSAHiSparseBackend subclasses Qwen4ExpQSABackend; pin False
    # explicitly so HiSparse (valid_counts != None) remains rejected.
    hisparse_backend = getattr(nvidia_qsa_mod, "Qwen4ExpQSAHiSparseBackend", None)
    if hisparse_backend is not None and hasattr(
        hisparse_backend, "supports_batch_invariance"
    ):
        hisparse_backend.supports_batch_invariance = classmethod(lambda cls: False)
    try:
        from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerBackend
    except (ImportError, ModuleNotFoundError):
        QSAIndexerBackend = None
    if QSAIndexerBackend is not None and hasattr(
        QSAIndexerBackend, "supports_batch_invariance"
    ):
        QSAIndexerBackend.supports_batch_invariance = classmethod(lambda cls: True)
    else:
        # Legacy vLLM <=0.32 fallback where indexer state lived in qsa_cache.
        try:
            from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend
        except ModuleNotFoundError:
            QSAStateBackend = None
        if QSAStateBackend is not None and hasattr(
            QSAStateBackend, "supports_batch_invariance"
        ):
            QSAStateBackend.supports_batch_invariance = classmethod(lambda cls: True)
    if not _install_v32_qsa_splitting_op():
        raise RuntimeError(
            "Qwen3.8 v0.32 QSA failed to register vllm::qwen38_qsa_run or patch "
            "Qwen4ExpQSAAttention._run_qsa"
        )
    _INSTALLED_V32 = True
    _INSTALLED = True
    return True


def install_qwen38_qsa_candidate() -> bool:
    """Keep native scores/top-k, resolve cutoff ties, and fix attention order."""

    global _INSTALLED, _INSTALLED_V32, _NATIVE_SELECTOR, _NATIVE_ATTENTION, _NATIVE_EXPAND
    global _ORDERED_EXPAND_IMPL, _FIXED_ATTENTION_IMPL, _NATIVE_QSA_MODULE
    global _STABLE_SELECTOR_IMPL
    from vllm.models.qwen4_exp.nvidia.ops import qsa as native_qsa

    native_path = Path(native_qsa.__file__).resolve()
    actual_sha256 = _sha256(native_path)
    if actual_sha256 not in _EXPECTED_NATIVE_QSA_SHA256S:
        raise RuntimeError(
            "unsupported native Qwen3.8 QSA source: "
            f"{native_path} has SHA-256 {actual_sha256}, expected one of "
            f"{sorted(_EXPECTED_NATIVE_QSA_SHA256S)}"
        )
    if actual_sha256 in _V32_PLUS_NATIVE_QSA_SHA256S:
        return _install_v32_qsa_candidate(native_qsa)

    if not hasattr(native_qsa, "qsa_select_paged_tokens"):
        raise RuntimeError("native Qwen3.8 QSA module lacks qsa_select_paged_tokens")
    if not hasattr(native_qsa, "qsa_sparse_paged_attention"):
        raise RuntimeError("native Qwen3.8 QSA module lacks qsa_sparse_paged_attention")
    if not hasattr(native_qsa, "expand_qsa_block_indices_cuda"):
        raise RuntimeError("native Qwen3.8 QSA module lacks expand_qsa_block_indices_cuda")
    current_select = native_qsa.qsa_select_paged_tokens
    current_attention = native_qsa.qsa_sparse_paged_attention
    current_expand = native_qsa.expand_qsa_block_indices_cuda
    if _INSTALLED:
        if (
            _INSTALLED_V32
            or current_select is not _STABLE_SELECTOR_IMPL
            or current_attention not in (_fixed_attention, _FIXED_ATTENTION_IMPL)
            or current_expand not in (_ordered_expand, _ORDERED_EXPAND_IMPL)
            or _NATIVE_ATTENTION is None
            or _NATIVE_EXPAND is None
        ):
            raise RuntimeError("Qwen3.8 QSA candidate binding changed after install")
        return True
    if getattr(current_select, "_batch_invariant_qwen38_qsa_candidate", False):
        raise RuntimeError("native Qwen3.8 selector was unexpectedly patched")
    if getattr(current_attention, "_batch_invariant_qwen38_qsa_candidate", False):
        raise RuntimeError("unexpected pre-existing Qwen3.8 attention patch")
    if getattr(current_expand, "_batch_invariant_qwen38_qsa_candidate", False):
        raise RuntimeError("unexpected pre-existing Qwen3.8 route expansion patch")
    _NATIVE_SELECTOR = current_select
    _NATIVE_ATTENTION = current_attention
    _NATIVE_EXPAND = current_expand
    from invariant_kernel.kernels.qwen38.qsa.qsa import (
        qwen38_qsa_fixed_route,
        qwen38_qsa_fixed_sparse_paged_attention,
        qwen38_qsa_ordered_expand_block_indices,
    )
    from .qsa_selection import qwen38_qsa_select_paged_tokens

    _STABLE_SELECTOR_IMPL = qwen38_qsa_select_paged_tokens
    _STABLE_SELECTOR_IMPL._batch_invariant_qwen38_qsa_candidate = True
    _ORDERED_EXPAND_IMPL = qwen38_qsa_ordered_expand_block_indices
    _ORDERED_EXPAND_IMPL._batch_invariant_qwen38_qsa_candidate = True
    _FIXED_ATTENTION_IMPL = qwen38_qsa_fixed_sparse_paged_attention
    _FIXED_ATTENTION_IMPL._batch_invariant_qwen38_qsa_candidate = True
    _NATIVE_QSA_MODULE = native_qsa
    native_qsa.qsa_select_paged_tokens = _STABLE_SELECTOR_IMPL
    native_qsa.expand_qsa_block_indices_cuda = _ordered_expand
    native_qsa.qsa_sparse_paged_attention = _fixed_attention
    if not hasattr(native_qsa, "qwen38_qsa_fixed_route"):
        native_qsa.qwen38_qsa_fixed_route = qwen38_qsa_fixed_route
    _INSTALLED_V32 = False
    _INSTALLED = True
    return True


def _module_prefix_chain(target: str) -> frozenset[str]:
    parts = target.split(".")
    return frozenset(".".join(parts[: idx + 1]) for idx in range(len(parts)))


def _is_missing_optional_target(
    exc: ModuleNotFoundError,
    target: str,
) -> bool:
    """Return True only when ``exc`` directly names ``target`` or one of its parent packages."""
    missing = exc.name
    return bool(missing) and missing in _module_prefix_chain(target)


def _is_plugin_explicitly_selected(plugin_name: str) -> bool:
    raw = os.environ.get("VLLM_PLUGINS")
    if not raw:
        return False
    tokens = {tok.strip() for tok in raw.split(",") if tok.strip()}
    return plugin_name in tokens


def register() -> None:
    """Install the Qwen3.8 QSA candidate automatically when vLLM batch invariance is active."""

    enabled = os.environ.get(_VLLM_INVARIANT_ENV, "0")
    if enabled not in {"0", "1"}:
        raise RuntimeError(f"{_VLLM_INVARIANT_ENV} must be 0 or 1")
    if enabled == "0":
        return

    explicitly_selected = _is_plugin_explicitly_selected("invariant_kernel_qwen38_qsa")
    try:
        # Import model before nvidia.qsa to avoid vLLM 0.32's circular import.
        try:
            import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        except ModuleNotFoundError as exc:
            if not _is_missing_optional_target(
                exc, "vllm.models.qwen4_exp.nvidia.model"
            ):
                raise
        import vllm.models.qwen4_exp.nvidia.ops.qsa  # noqa: F401
    except ModuleNotFoundError as exc:
        if not _is_missing_optional_target(
            exc, "vllm.models.qwen4_exp.nvidia.ops.qsa"
        ):
            raise
        if explicitly_selected:
            raise
        return

    from .qwen4_moe_bridge import install_vllm_qwen4_moe_bridge

    try:
        install_vllm_qwen4_moe_bridge()
    except ModuleNotFoundError as exc:
        if not (
            exc.name is not None
            and (
                exc.name == "vllm"
                or exc.name.startswith("vllm.models.qwen4_exp")
                or exc.name == "transformers"
                or exc.name.startswith("transformers.")
            )
        ):
            raise

    install_qwen38_qsa_candidate()
    from .qsa_output_gate import install_qwen38_qsa_output_gate

    install_qwen38_qsa_output_gate()


__all__ = [
    "install_qwen38_qsa_candidate",
    "register",
]
