# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Install the 0-ULP GLM-5.3 (``glm_moe_dsa``) forward & autograd operators.

Binds every GLM-5.3 device operator onto an official Hugging Face or VeOmni
``GlmMoeDsaForCausalLM`` before FSDP2 sharding without replacing any
``nn.Parameter`` or mutating checkpoint keys:

- **High-precision (BF16 / FP32) operators** (unchanged across BF16 and FP8 modes):
  - ``embed_tokens`` and ``lm_head`` (``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")``
    + chunked selected-logprob ``sm100_selected`` for ``V=154,880``)
  - All RMSNorms (``sm100_rms_norm_forward(..., zero_centered=False, use_rsqrt=True,
    use_gemma_sum=True)`` + ``sm100_rms_norm_backward``)
  - FP32 NoAux-TC Sigmoid MoE Router (``glm5_topk_router``)
  - Full DSA Lightning Indexer + ``IndexShare`` (``@torch.no_grad()``, FP32
    ``weights_proj`` via ``glm5_router_logits``, FP32 ``k_norm`` via
    ``glm5_layernorm_fp32``, Interleaved RoPE, ``glm5_indexer_scores_and_topk_contiguous``)
  - ``kv_a_proj_with_mqa`` (``N=576`` BF16 ``deep_gemm``)
  - Absorbed ``kv_b_proj`` (``glm5_mla_absorb_q`` / ``glm5_mla_project_v`` in BF16)
  - ``glm5_sparse_mla_autograd``
  - Interleaved RoPE (``rope_theta=8,000,000``)
- **Dual-precision (BF16 or FP8 W8A8) operators**:
  - MoE routed experts (``sm100_swiglu_moe_*`` / ``ep_all2all_moe`` in BF16;
    ``sm100_fp8_swiglu_moe_autograd`` / topology-invariant FP8 EP all-to-all in FP8 W8A8)
  - Shared experts (``mlp.shared_experts.*``), 3 dense MLPs (``mlp.*``), and
    128-aligned MLA projections (``q_a_proj``, ``q_b_proj``, ``o_proj``) with
    ``bf16_silu_mul`` activation.

Acyclic boundary: imports strictly from ``invariant_kernel.kernels`` and
sibling ``integrations.transformers`` modules (never ``veomni``/``verl``/``vllm``).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial, wraps
from pathlib import Path
import sys
import threading
from types import MethodType
from typing import Any, NamedTuple, Optional
import weakref

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .._gradient_checkpointing import call_with_gradient_checkpointing
from invariant_kernel.kernels.common.arch import is_sm100, is_sm103
from invariant_kernel.kernels.common.checkpoint_frame import (
    active_checkpoint_frame as _active_checkpoint_frame,
)
from invariant_kernel.kernels.common.cute_aot_cache import load_or_compile_cute_aot
from invariant_kernel.kernels.common.fp8.backward import (
    sm100_fp8_linear_backward,
    sm100_fp8_swiglu_mlp_backward,
)
from invariant_kernel.kernels.common.fp8.linear import (
    sm100_fp8_linear_autograd,
    sm100_fp8_linear_eligible,
)
from invariant_kernel.kernels.common.fp8.moe import (
    sm100_fp8_swiglu_moe_autograd,
)
from invariant_kernel.kernels.common.fp8.quant import (
    extract_fp8_weight_for_deepgemm as _extract_fp8_weight_pair,
    is_fp8_weight_carrier as _is_fp8_weight_wrapper,
)
from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)
from invariant_kernel.kernels.common.linear.fixed_matmul import _fixed_matmul
from invariant_kernel.kernels.common.linear.sm100_core import (
    _EVICT_POLICY_HINTS,
    _compile_quack_module,
    run_deepgemm_nt_into,
    run_sm100_spec_into,
)
from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul
from invariant_kernel.kernels.common.moe.sm100_swiglu import (
    infer_geometry,
    sm100_cast_expert_weights_bf16,
    sm100_swiglu_moe_forward,
    sm100_swiglu_moe_forward_with_state,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
    sm100_swiglu_moe_backward,
    sm100_swiglu_moe_backward_from_state,
)
from invariant_kernel.kernels.glm5.router_rope import (
    GLM5_HIDDEN_SIZE,
    GLM5_MAX_POSITION_EMBEDDINGS,
    GLM5_NUM_EXPERTS as GLM5_FULL_ROUTED_EXPERTS,
    GLM5_ROPE_DIM,
    GLM5_ROPE_THETA,
)
from .._fp32_preserve import preserve_fp32_state_across_module_to
from .._moe_ep_base import Fp32WeightCarrier, local_expert_bf16, resolve_ep_state
from .._packed_row_metadata import validate_right_padded_lengths
from .._rms_norm_base import has_module_hooks as _has_module_hooks
from .._rms_norm_base import make_sm100_rms_norm_fns
from ..controlled_linear import controlled_linear

GLM5_VOCAB_SIZE = 154_880
_GLM5_HEAD_QUACK_SPEC = "Q_256x256_c21_clc_z16M_s6e1_wLast"
_GLM5_HEAD_ROWMAX_TILE_N = 256
_GLM5_HEAD_ROWMAX_NTILES = GLM5_VOCAB_SIZE // _GLM5_HEAD_ROWMAX_TILE_N  # 605 exact
_GLM5_HEAD_ROWMAX_LOCK = threading.Lock()
_GLM5_HEAD_ROWMAX_RUNNER: (
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None] | None
) = None
GLM5_FULL_LAYERS = 78
GLM5_FULL_DENSE_LAYERS = 3
GLM5_FULL_SPARSE_LAYERS = 75
_ROPE_INITIAL_CAP = 65_536
_ROPE_GROWTH_STEP = 8_192

_FP8_LINEAR_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_a_proj",
    ".self_attn.q_b_proj",
    ".self_attn.o_proj",
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".mlp.shared_experts.gate_proj",
    ".mlp.shared_experts.up_proj",
    ".mlp.shared_experts.down_proj",
)

_FP32_PARAM_SUFFIXES: tuple[str, ...] = (
    ".mlp.gate.weight",
    ".indexer.weights_proj.weight",
)

_FP32_BUFFER_LEAVES: frozenset[str] = frozenset(
    {"e_score_correction_bias", "inv_freq", "original_inv_freq"}
)

_load_glm5_deep_gemm = make_deep_gemm_loader(
    required_version=DEFAULT_DEEP_GEMM_VERSION,
    consumer_label="GLM-5.3",
    require_bf16_gemm_nt=True,
    track_sys_modules=True,
)
_CACHED_DG_MOD: Any = None
_CACHED_BF16_GEMM_NT: Any = None
_ROPE_CACHE_LOCK = threading.Lock()
_ROPE_CACHE: dict[tuple[torch.device, int, float], torch.Tensor] = {}

# Weak-keyed per-CheckpointFrame cache of Pass-1 non-differentiable indexer top-k
# indices (already uint16-packed when max_doc_len < 65535). Keys are PyTorch
# `_CheckpointFrame` instances, so entries share the exact same Tensor object
# already kept alive via `prev_topk_indices` across layers (0 extra peak HBM) and
# are deterministically freed by refcounting when each layer's backward finishes
# (even under `gc.disable()`, multi-microbatching, `retain_graph=True`, or errors).
_CHECKPOINT_INDEXER_TOPK_LOCK = threading.Lock()
_CHECKPOINT_INDEXER_TOPK_CACHE: weakref.WeakKeyDictionary[
    Any, dict[int, list[torch.Tensor]]
] = weakref.WeakKeyDictionary()
_CHECKPOINT_INDEXER_RECOMP_CURSOR: weakref.WeakKeyDictionary[
    Any, dict[tuple[int, int], int]
] = weakref.WeakKeyDictionary()

# Weak-keyed per-CheckpointFrame cache of Pass-1 MoE router `topk_ids` (packed to
# uint8 when n_routed_experts <= 256 -> 512 KiB/layer @ 64K tokens = 38 MiB total
# across 75 layers; int32 fallback for >256). Ensures Pass-2 FP8 Sparse MLA
# recomputation never flips MoE expert assignments between Pass-1 and Pass-2 while
# still computing fresh differentiable `router_logits` and `topk_weights`.
_CHECKPOINT_ROUTER_TOPK_LOCK = threading.Lock()
_CHECKPOINT_ROUTER_TOPK_CACHE: weakref.WeakKeyDictionary[
    Any, dict[int, list[torch.Tensor]]
] = weakref.WeakKeyDictionary()
_CHECKPOINT_ROUTER_RECOMP_CURSOR: weakref.WeakKeyDictionary[
    Any, dict[tuple[int, int], int]
] = weakref.WeakKeyDictionary()


def _can_reuse_checkpoint_indexer(indexer: torch.nn.Module) -> bool:
    """Return True iff ``indexer`` is the stateless ``@torch.no_grad()`` invariant indexer.

    Gates recompute skipping strictly to non-differentiable indexers without
    module hooks so any custom/auxiliary-loss indexer or hook is never bypassed.
    """
    if getattr(indexer.forward, "__func__", None) is not _glm5_indexer_forward:
        return False
    for mod in indexer.modules():
        if _has_module_hooks(mod):
            return False
    return True


def _store_checkpoint_frame_tensor(
    lock: threading.Lock,
    cache: weakref.WeakKeyDictionary[Any, dict[int, list[torch.Tensor]]],
    frame: Any,
    mod_id: int,
    tensor: torch.Tensor,
) -> None:
    with lock:
        per_mod = cache.get(frame)
        if per_mod is None:
            per_mod = {}
            cache[frame] = per_mod
        entries = per_mod.get(mod_id)
        if entries is None:
            per_mod[mod_id] = [tensor]
        else:
            entries.append(tensor)


def _lookup_checkpoint_frame_tensor(
    lock: threading.Lock,
    cache: weakref.WeakKeyDictionary[Any, dict[int, list[torch.Tensor]]],
    cursor_cache: weakref.WeakKeyDictionary[Any, dict[tuple[int, int], int]],
    frame: Any,
    mod_id: int,
) -> torch.Tensor | None:
    with lock:
        per_mod = cache.get(frame)
        if per_mod is None:
            return None
        entries = per_mod.get(mod_id)
        if not entries:
            return None
        if len(entries) == 1:
            return entries[0]
        try:
            gid = int(torch._C._current_graph_task_id())
        except Exception:
            gid = -1
        cursors = cursor_cache.get(frame)
        if cursors is None:
            cursors = {}
            cursor_cache[frame] = cursors
        key = (mod_id, gid)
        idx = cursors.get(key, 0)
        if idx >= len(entries):
            return None
        cursors[key] = idx + 1
        return entries[idx]


def _store_checkpoint_indexer_topk(
    frame: Any,
    attn_id: int,
    topk_indices: torch.Tensor,
) -> None:
    _store_checkpoint_frame_tensor(
        _CHECKPOINT_INDEXER_TOPK_LOCK,
        _CHECKPOINT_INDEXER_TOPK_CACHE,
        frame,
        attn_id,
        topk_indices,
    )


def _lookup_checkpoint_indexer_topk(frame: Any, attn_id: int) -> torch.Tensor | None:
    return _lookup_checkpoint_frame_tensor(
        _CHECKPOINT_INDEXER_TOPK_LOCK,
        _CHECKPOINT_INDEXER_TOPK_CACHE,
        _CHECKPOINT_INDEXER_RECOMP_CURSOR,
        frame,
        attn_id,
    )


def _store_checkpoint_router_topk(
    frame: Any,
    gate_id: int,
    topk_indices: torch.Tensor,
    *,
    num_experts: int,
) -> None:
    packed = (
        topk_indices.detach().to(dtype=torch.uint8).contiguous()
        if int(num_experts) <= 256
        else topk_indices.detach().to(dtype=torch.int32).contiguous()
    )
    _store_checkpoint_frame_tensor(
        _CHECKPOINT_ROUTER_TOPK_LOCK,
        _CHECKPOINT_ROUTER_TOPK_CACHE,
        frame,
        gate_id,
        packed,
    )


def _lookup_checkpoint_router_topk(frame: Any, gate_id: int) -> torch.Tensor | None:
    return _lookup_checkpoint_frame_tensor(
        _CHECKPOINT_ROUTER_TOPK_LOCK,
        _CHECKPOINT_ROUTER_TOPK_CACHE,
        _CHECKPOINT_ROUTER_RECOMP_CURSOR,
        frame,
        gate_id,
    )


def _get_bf16_gemm_nt() -> Any:
    """Return cached ``deep_gemm.bf16_gemm_nt`` with ``sys.modules`` invalidation."""
    global _CACHED_DG_MOD, _CACHED_BF16_GEMM_NT
    mod = _CACHED_DG_MOD
    if mod is not None and sys.modules.get("deep_gemm") is mod:
        return _CACHED_BF16_GEMM_NT
    mod = _load_glm5_deep_gemm()
    fn = mod.bf16_gemm_nt
    _CACHED_DG_MOD = mod
    _CACHED_BF16_GEMM_NT = fn
    return fn


# ---------------------------------------------------------------------------
# Precision Classification & FP32 Parameter/Buffer Preservation
# ---------------------------------------------------------------------------


def _normalize_module_name(name: str) -> str:
    cleaned = name
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


def is_glm5_fp32_param_name(name: str) -> bool:
    """Return True for GLM-5.3 Parameters that must stay FP32 under FSDP2."""
    cleaned = _normalize_module_name(name)
    if cleaned in ("mlp.gate.weight", "indexer.weights_proj.weight"):
        return True
    return cleaned.endswith(_FP32_PARAM_SUFFIXES)


def is_glm5_fp32_buffer_name(name: str) -> bool:
    """Return True for GLM-5.3 Buffers that must stay FP32 across ``.to()``."""
    cleaned = _normalize_module_name(name)
    leaf = cleaned.rsplit(".", 1)[-1]
    return leaf in _FP32_BUFFER_LEAVES


def is_glm5_fp32_state_name(name: str) -> bool:
    """Return True for any GLM-5.3 Parameter or Buffer kept in FP32."""
    return is_glm5_fp32_param_name(name) or is_glm5_fp32_buffer_name(name)


def glm5_fp32_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return all FP32-contract Parameters (``mlp.gate.weight``, ``indexer.weights_proj.weight``)."""
    return [
        param
        for name, param in model.named_parameters()
        if is_glm5_fp32_param_name(name)
    ]


def ensure_meta_glm5_fp32_params(model: torch.nn.Module) -> None:
    """Keep meta-initialized FP32 Parameters and ``e_score_correction_bias`` in FP32."""
    with torch.no_grad():
        for param in glm5_fp32_parameters(model):
            if param.is_meta and param.dtype is not torch.float32:
                param.data = param.data.to(dtype=torch.float32)
        for name, buf in model.named_buffers():
            if is_glm5_fp32_buffer_name(name) and buf.is_meta and buf.dtype is not torch.float32:
                buf.data = buf.data.to(dtype=torch.float32)


def preserve_glm5_fp32_params(model: torch.nn.Module) -> torch.nn.Module:
    """Preserve FP32 router, indexer ``weights_proj``, ``e_score_correction_bias``, and RoPE buffers across ``model.to()``."""
    return preserve_fp32_state_across_module_to(
        model,
        is_param=is_glm5_fp32_param_name,
        is_buffer=is_glm5_fp32_buffer_name,
        guard_attr="_glm5_preserve_fp32_across_to",
    )


def glm5_is_fp8_linear_name(
    name: str,
    weight_shape: tuple[int, int] | torch.Size,
) -> bool:
    """Return True strictly for GLM-5.3 linear leaves eligible for FP8 W8A8.

    Quantizable leaves (matching ``glm5-vllm-plugin``):
      - 128-aligned MLA projections: ``q_a_proj``, ``q_b_proj``, ``o_proj``
      - Dense MLPs (layers 0..2): ``mlp.{gate_proj,up_proj,down_proj}``
      - Shared experts (layers 3..77): ``mlp.shared_experts.{gate_proj,up_proj,down_proj}``

    Always excluded (high-precision BF16/FP32):
      - ``embed_tokens``, ``lm_head``, ``kv_a_proj_with_mqa``, ``kv_b_proj``,
        ``indexer.*`` (``wq_b``, ``wk``, ``weights_proj``), ``mlp.gate``.
    """
    cleaned = _normalize_module_name(name)
    if (
        cleaned == "lm_head"
        or cleaned.endswith(".lm_head")
        or ".indexer." in cleaned
        or cleaned.endswith(".kv_a_proj_with_mqa")
        or cleaned.endswith(".kv_b_proj")
        or cleaned.endswith(".mlp.gate")
    ):
        return False
    prefixed = f".{cleaned}"
    if not prefixed.endswith(_FP8_LINEAR_SUFFIXES):
        return False
    if len(weight_shape) != 2:
        return False
    out_features, in_features = int(weight_shape[0]), int(weight_shape[1])
    return sm100_fp8_linear_eligible(in_features=in_features, out_features=out_features)


# ---------------------------------------------------------------------------
# 0-ULP BF16 & FP8 W8A8 Linear Operators
# ---------------------------------------------------------------------------


def glm5_bf16_linear_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write 0-ULP BF16 ``x @ weight.T`` into ``out`` via ``deep_gemm.bf16_gemm_nt``."""
    if x.ndim != 2 or weight.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"glm5_bf16_linear_into expects 2D tensors, got x={tuple(x.shape)} "
            f"w={tuple(weight.shape)} out={tuple(out.shape)}"
        )
    m, k = int(x.shape[0]), int(x.shape[1])
    n, k_w = int(weight.shape[0]), int(weight.shape[1])
    if k != k_w or tuple(out.shape) != (m, n):
        raise ValueError(
            f"glm5_bf16_linear_into shape mismatch: x={tuple(x.shape)}, "
            f"w={tuple(weight.shape)}, out={tuple(out.shape)}"
        )
    if m == 0 or n == 0:
        return out
    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError("GLM-5.3 BF16 linear requires NVIDIA B200/SM100 CUDA tensors")

    x_c = x if (x.dtype is torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    w_c = (
        weight
        if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
        else weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
    )
    out_c = out if (out.dtype is torch.bfloat16 and out.is_contiguous()) else torch.empty((m, n), device=x.device, dtype=torch.bfloat16)

    dev = x_c.device
    dev_idx = dev.index
    need_ctx = dev_idx is not None and dev_idx != torch.cuda.current_device()
    if n == GLM5_VOCAB_SIZE and k == GLM5_HIDDEN_SIZE and m >= 256 and m % 256 == 0:
        if need_ctx:
            with torch.cuda.device(dev):
                run_sm100_spec_into(
                    x_c,
                    w_c,
                    out_c,
                    spec=_GLM5_HEAD_QUACK_SPEC,
                    load_deep_gemm_fn=_load_glm5_deep_gemm,
                )
        else:
            run_sm100_spec_into(
                x_c,
                w_c,
                out_c,
                spec=_GLM5_HEAD_QUACK_SPEC,
                load_deep_gemm_fn=_load_glm5_deep_gemm,
            )
    elif k % 64 == 0 and n >= 64 and n % 64 == 0:
        if is_sm103(dev):
            run_deepgemm_nt_into(
                x_c,
                w_c,
                out_c,
                load_deep_gemm_fn=_load_glm5_deep_gemm,
                compiled_dims="nk",
            )
        else:
            bf16_gemm_nt = _get_bf16_gemm_nt()
            if need_ctx:
                with torch.cuda.device(dev):
                    bf16_gemm_nt(x_c, w_c, out_c, compiled_dims="nk")
            else:
                bf16_gemm_nt(x_c, w_c, out_c, compiled_dims="nk")
    else:
        res = _fixed_matmul(x_c, w_c, output_dtype=torch.bfloat16)
        out_c.copy_(res)

    if out_c is not out:
        out.copy_(out_c)
    return out


from invariant_kernel.kernels.glm5.head_rowmax_gemm import (
    _get_glm5_head_rowmax_runner,
)


def glm5_head_sm100_linear_with_rowmax_into(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    row_max_out: torch.Tensor,
    *,
    workspace: dict | None = None,
) -> None:
    """Execute 0-ULP SM100 GLM-5.3 LM-head ``(154880, 6144)`` GEMM with fused BF16-rounded rowmax.

    Requires ``M % 256 == 0`` (exact 605 N-tiles of 256 -> zero OOB for ``ColVecReduce(check_oob=False)``).
    """
    if hidden_states.ndim != 2 or weight.ndim != 2 or output.ndim != 2:
        raise ValueError(
            f"glm5_head_sm100_linear_with_rowmax_into expects 2D tensors, got "
            f"x={tuple(hidden_states.shape)} w={tuple(weight.shape)} out={tuple(output.shape)}"
        )
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    n, k_w = int(weight.shape[0]), int(weight.shape[1])
    if (
        n != GLM5_VOCAB_SIZE
        or k != GLM5_HIDDEN_SIZE
        or k_w != GLM5_HIDDEN_SIZE
        or tuple(output.shape) != (m, n)
    ):
        raise ValueError(
            f"GLM-5.3 LM head rowmax expects (M, {GLM5_HIDDEN_SIZE}) x ({GLM5_VOCAB_SIZE}, {GLM5_HIDDEN_SIZE}), "
            f"got x={tuple(hidden_states.shape)} w={tuple(weight.shape)} out={tuple(output.shape)}"
        )
    if m == 0:
        return
    if m % 256 != 0:
        raise ValueError(
            f"GLM-5.3 LM head rowmax requires M % 256 == 0 for check_oob=False, got M={m}"
        )
    if (
        tuple(row_max_out.shape) != (m,)
        or row_max_out.dtype is not torch.float32
        or not row_max_out.is_cuda
        or row_max_out.device != hidden_states.device
    ):
        raise RuntimeError(
            f"GLM-5.3 LM head row_max_out must be CUDA FP32 shape {(m,)} on input device, "
            f"got shape={tuple(row_max_out.shape)} dtype={row_max_out.dtype}"
        )
    if not hidden_states.is_cuda or not is_sm100(hidden_states.device):
        raise RuntimeError("GLM-5.3 LM head rowmax requires NVIDIA B200/GB300 SM100 CUDA tensors")

    x_c = (
        hidden_states
        if (hidden_states.dtype is torch.bfloat16 and hidden_states.is_contiguous())
        else hidden_states.to(torch.bfloat16).contiguous()
    )
    w_c = (
        weight
        if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
        else weight.to(device=hidden_states.device, dtype=torch.bfloat16).contiguous()
    )
    out_c = (
        output
        if (output.dtype is torch.bfloat16 and output.is_contiguous())
        else torch.empty((m, n), device=hidden_states.device, dtype=torch.bfloat16)
    )
    with torch.cuda.device(x_c.device):
        if workspace is None:
            pmax = torch.empty(
                (m, _GLM5_HEAD_ROWMAX_NTILES), dtype=torch.float32, device=x_c.device
            )
        else:
            buf = workspace.get("head_rowmax_pmax")
            if (
                buf is None
                or buf.device != x_c.device
                or buf.dtype != torch.float32
                or buf.shape[1] != _GLM5_HEAD_ROWMAX_NTILES
                or buf.shape[0] < m
            ):
                buf = torch.empty(
                    (m, _GLM5_HEAD_ROWMAX_NTILES), dtype=torch.float32, device=x_c.device
                )
                workspace["head_rowmax_pmax"] = buf
            pmax = buf[:m]
        runner = _get_glm5_head_rowmax_runner()
        runner(x_c, w_c, out_c, pmax)
        torch.amax(pmax, dim=1, out=row_max_out)
    if out_c is not output:
        output.copy_(out_c)


def glm5_bf16_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute 0-ULP BF16 ``x @ weight.T`` via ``deep_gemm.bf16_gemm_nt(..., compiled_dims='nk')``."""
    m = int(x.shape[0])
    n = int(weight.shape[0])
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    return glm5_bf16_linear_into(x, weight, out)


class _Glm5RowParallelTreeLinearFn(torch.autograd.Function):
    """0-ULP row-parallel linear replaying ``tp_tree_leaves`` TP partial sums with FP8/BF16 bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        tp_tree_leaves: int,
        use_fp8: bool,
        use_ue8m0: bool,
    ) -> torch.Tensor:
        from invariant_kernel.kernels.glm5.ep_tree import (
            glm5_bf16_row_parallel_tree_forward,
            glm5_fp8_row_parallel_tree_forward,
        )

        orig_shape = x.shape
        x_2d = (
            x
            if (x.ndim == 2 and x.is_contiguous() and x.dtype is torch.bfloat16)
            else x.reshape(-1, int(orig_shape[-1])).to(torch.bfloat16).contiguous()
        )
        if use_fp8:
            out_2d = glm5_fp8_row_parallel_tree_forward(
                x_2d,
                weight,
                tp_tree_leaves=int(tp_tree_leaves),
                use_ue8m0=bool(use_ue8m0),
            )
        else:
            out_2d = glm5_bf16_row_parallel_tree_forward(
                x_2d,
                weight,
                tp_tree_leaves=int(tp_tree_leaves),
                bf16_linear_fn=glm5_bf16_linear_forward,
            )
        ctx.x_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.use_fp8 = bool(use_fp8)
        if any(bool(ctx.needs_input_grad[i]) for i in range(2)):
            ctx.save_for_backward(x_2d, weight)
        out = out_2d.view(*orig_shape[:-1], int(out_2d.shape[-1]))
        return out if out.dtype is x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None, None, None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        x_2d, weight = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, int(grad_output.shape[-1]))
        if g_2d.dtype is not torch.bfloat16 or not g_2d.is_contiguous():
            g_2d = g_2d.to(torch.bfloat16).contiguous()
        if ctx.use_fp8 and g_2d.is_cuda and is_sm100(g_2d.device):
            dx_2d, dw = sm100_fp8_linear_backward(
                g_2d,
                x_2d,
                weight,
                need_x=need_x,
                need_w=need_w,
                x_dtype=ctx.x_dtype,
                w_dtype=ctx.w_dtype,
            )
            dx = None if dx_2d is None else dx_2d.view(ctx.x_shape)
            return dx, dw, None, None, None
        dx = None
        dw = None
        if need_x:
            w_b = weight if weight.dtype is torch.bfloat16 else weight.to(torch.bfloat16)
            dx_2d = torch.mm(g_2d, w_b)
            if ctx.x_dtype is not torch.bfloat16:
                dx_2d = dx_2d.to(ctx.x_dtype)
            dx = dx_2d.view(ctx.x_shape)
        if need_w:
            dw = torch.mm(g_2d.t(), x_2d)
            if ctx.w_dtype is not torch.bfloat16:
                dw = dw.to(ctx.w_dtype)
        return dx, dw, None, None, None


def _glm5_bf16_linear_forward(self: torch.nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.bias is not None:
        raise RuntimeError("GLM-5.3 invariant BF16 linear does not admit biases")
    tp_leaves = int(getattr(self, "_glm5_tp_tree_leaves", 1))
    if tp_leaves > 1 and hidden_states.is_cuda:
        return _Glm5RowParallelTreeLinearFn.apply(
            hidden_states, self.weight, tp_leaves, False, True
        )
    return controlled_linear(
        hidden_states,
        self.weight,
        glm5_bf16_linear_forward,
        allow_cpu_reference=not hidden_states.is_cuda,
    )


def _glm5_fp8_linear_forward(self: torch.nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.bias is not None:
        raise RuntimeError("GLM-5.3 invariant FP8 linear does not admit biases")
    use_ue8m0 = bool(getattr(self, "_glm5_fp8_use_ue8m0", True))
    tp_leaves = int(getattr(self, "_glm5_tp_tree_leaves", 1))
    if tp_leaves > 1 and hidden_states.is_cuda:
        return _Glm5RowParallelTreeLinearFn.apply(
            hidden_states, self.weight, tp_leaves, True, use_ue8m0
        )
    return sm100_fp8_linear_autograd(
        hidden_states,
        self.weight,
        use_ue8m0=use_ue8m0,
        fp8_backward=True,
    )


# ---------------------------------------------------------------------------
# 0-ULP RMSNorm (zero_centered=False, use_rsqrt=True, use_gemma_sum=True)
# ---------------------------------------------------------------------------


_Glm5RMSNormFn, _Glm5FusedAddRMSNormFn = make_sm100_rms_norm_fns(
    zero_centered=False,
    use_rsqrt=True,
    use_gemma_sum=True,
    error_prefix="GLM-5.3",
    required_widths=(512, 2048, 6144),
)


def _glm5_rms_norm_forward(self: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-5)))
    return _Glm5RMSNormFn.apply(hidden_states, self.weight, eps)


def _glm5_decoder_layer_body(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values: Any | None = None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    prev_topk_indices: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """0-ULP GLM-5.3 decoder layer with fused post-attention residual-add + RMSNorm."""
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _, topk_indices = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        prev_topk_indices=prev_topk_indices,
        **kwargs,
    )

    post_norm = self.post_attention_layernorm
    if (
        hidden_states.is_cuda
        and is_sm100(hidden_states.device)
        and hidden_states.dtype is torch.bfloat16
        and residual.dtype is torch.bfloat16
        and hidden_states.shape == residual.shape
        and getattr(post_norm, "_glm5_invariant_norm", False)
        and getattr(post_norm.forward, "__func__", None) is _glm5_rms_norm_forward
        and not _has_module_hooks(post_norm)
    ):
        from invariant_kernel.kernels.common.rms_norm import SM100_RMS_NORM_WIDTHS

        if (
            int(hidden_states.shape[-1]) in SM100_RMS_NORM_WIDTHS
            and post_norm.weight.device == hidden_states.device
            and post_norm.weight.dtype in (torch.float32, torch.bfloat16)
        ):
            eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))
            hidden_states, residual = _Glm5FusedAddRMSNormFn.apply(
                hidden_states, residual, post_norm.weight, eps
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_norm(hidden_states)
    else:
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = post_norm(hidden_states)

    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states, topk_indices


@wraps(_glm5_decoder_layer_body)
def _glm5_decoder_layer_forward(
    self: torch.nn.Module,
    *args: Any,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return call_with_gradient_checkpointing(
        self, _glm5_decoder_layer_body, *args, **kwargs
    )


# ---------------------------------------------------------------------------
# Dense MLP & Shared Expert SiLU*Up (0-ULP bf16_silu_mul + exact autograd)
# ---------------------------------------------------------------------------


def _launch_silu_mul_bwd_sm100(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused BF16 ``d(silu(gate) * up)`` backward kernel on SM100."""
    import triton

    from invariant_kernel.kernels.common.moe.shared_expert_vjp import (
        _shared_silu_mul_bwd_kernel,
    )

    g_c = gate if gate.is_contiguous() else gate.contiguous()
    u_c = up if up.is_contiguous() else up.contiguous()
    da_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
    dgate = torch.empty_like(g_c)
    dup = torch.empty_like(u_c)
    n_elems = int(g_c.numel())
    if n_elems > 0:
        with torch.cuda.device(g_c.device):
            _shared_silu_mul_bwd_kernel[(triton.cdiv(n_elems, 2048),)](
                g_c,
                u_c,
                da_c,
                dgate,
                dup,
                n_elems,
                BLOCK=2048,
                num_warps=8,
            )
    return dgate, dup


class _Glm5Bf16SiluMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(gate, up)
        if gate.is_cuda and gate.dtype is torch.bfloat16 and is_sm100(gate.device):
            g_c = gate if gate.is_contiguous() else gate.contiguous()
            u_c = up if up.is_contiguous() else up.contiguous()
            return bf16_silu_mul(g_c, u_c)
        return F.silu(gate) * up

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        gate, up = ctx.saved_tensors
        need_g = bool(ctx.needs_input_grad[0])
        need_u = bool(ctx.needs_input_grad[1])
        if not (need_g or need_u):
            return None, None
        g_out = grad_output if grad_output.dtype is gate.dtype else grad_output.to(gate.dtype)
        if (
            need_g
            and need_u
            and gate.is_cuda
            and gate.dtype is torch.bfloat16
            and up.dtype is torch.bfloat16
            and is_sm100(gate.device)
        ):
            return _launch_silu_mul_bwd_sm100(gate, up, g_out)
        dgate = torch.ops.aten.silu_backward(g_out * up, gate) if need_g else None
        dup = (g_out * F.silu(gate)) if need_u else None
        return dgate, dup


def _glm5_bf16_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad):
        return _Glm5Bf16SiluMulFn.apply(gate, up)
    if gate.is_cuda and gate.dtype is torch.bfloat16 and is_sm100(gate.device):
        g_c = gate if gate.is_contiguous() else gate.contiguous()
        u_c = up if up.is_contiguous() else up.contiguous()
        return bf16_silu_mul(g_c, u_c)
    return F.silu(gate) * up


def _glm5_swiglu_mlp_fwd_core(
    x_2d: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    *,
    use_fp8: bool,
    use_ue8m0: bool,
    save_intermediates: bool,
    down_tp_tree_leaves: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """0-ULP SwiGLU MLP forward sharing one FP8 input quantization across gate/up."""
    m = int(x_2d.shape[0])
    out_dim = int(down_w.shape[0])
    inter = int(gate_w.shape[0])
    dev = x_2d.device
    if m == 0:
        empty_out = torch.empty((0, out_dim), device=dev, dtype=torch.bfloat16)
        if save_intermediates:
            empty_i = torch.empty((0, inter), device=dev, dtype=torch.bfloat16)
            return empty_out, empty_i, empty_i, empty_i
        return empty_out, None, None, None

    if use_fp8:
        from invariant_kernel.kernels.common.fp8.linear import (
            sm100_fp8_linear_forward,
            sm100_fp8_linear_forward_prequant,
        )
        from invariant_kernel.kernels.common.fp8.quant import (
            fp8_quantize_act_1x128,
        )

        x_fp8, x_scale = fp8_quantize_act_1x128(x_2d, use_ue8m0=use_ue8m0, pack_ue8m0=True)
        wg_fp8, wg_scale = _extract_fp8_weight_pair(gate_w, use_ue8m0=use_ue8m0)
        gate = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, wg_fp8, wg_scale)
        del wg_fp8, wg_scale
        wu_fp8, wu_scale = _extract_fp8_weight_pair(up_w, use_ue8m0=use_ue8m0)
        up = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, wu_fp8, wu_scale)
        del x_fp8, x_scale, wu_fp8, wu_scale
        act = bf16_silu_mul(gate, up)
        if not save_intermediates:
            del gate, up
        if down_tp_tree_leaves > 1:
            from invariant_kernel.kernels.glm5.ep_tree import (
                glm5_fp8_row_parallel_tree_forward,
            )

            out = glm5_fp8_row_parallel_tree_forward(
                act,
                down_w,
                tp_tree_leaves=down_tp_tree_leaves,
                use_ue8m0=use_ue8m0,
            )
        else:
            wd_fp8, wd_scale = _extract_fp8_weight_pair(down_w, use_ue8m0=use_ue8m0)
            out = sm100_fp8_linear_forward(act, wd_fp8, wd_scale, use_ue8m0=use_ue8m0)
            del wd_fp8, wd_scale
    else:
        gate = glm5_bf16_linear_forward(x_2d, gate_w)
        up = glm5_bf16_linear_forward(x_2d, up_w)
        act = bf16_silu_mul(gate, up)
        if not save_intermediates:
            del gate, up
        if down_tp_tree_leaves > 1:
            from invariant_kernel.kernels.glm5.ep_tree import (
                glm5_bf16_row_parallel_tree_forward,
            )

            out = glm5_bf16_row_parallel_tree_forward(
                act,
                down_w,
                tp_tree_leaves=down_tp_tree_leaves,
                bf16_linear_fn=glm5_bf16_linear_forward,
            )
        else:
            out = glm5_bf16_linear_forward(act, down_w)

    if save_intermediates:
        return out, gate, up, act
    return out, None, None, None


def _glm5_swiglu_mlp_bwd_core(
    grad_bf16: torch.Tensor,
    x_c: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    act: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    *,
    needs: tuple[bool, bool, bool, bool],
    x_dtype: torch.dtype,
    wg_dtype: torch.dtype,
    wu_dtype: torch.dtype,
    wd_dtype: torch.dtype,
    dx_accum: torch.Tensor | None = None,
    use_fp8: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused FP8 or BF16 STE SwiGLU MLP backward."""
    need_x, need_wg, need_wu, need_wd = needs
    if not (need_x or need_wg or need_wu or need_wd):
        return dx_accum, None, None, None

    if use_fp8 and x_c.is_cuda and is_sm100(x_c.device):
        return sm100_fp8_swiglu_mlp_backward(
            grad_bf16,
            x_c,
            gate,
            up,
            act,
            gate_w,
            up_w,
            down_w,
            needs=needs,
            x_dtype=x_dtype,
            wg_dtype=wg_dtype,
            wu_dtype=wu_dtype,
            wd_dtype=wd_dtype,
            dx_accum=dx_accum,
        )

    m = int(x_c.shape[0])
    if m == 0:
        dx_empty = (
            dx_accum
            if dx_accum is not None
            else (torch.empty_like(x_c, dtype=x_dtype) if need_x else None)
        )
        dw_g = torch.zeros_like(gate_w, dtype=wg_dtype) if need_wg else None
        dw_u = torch.zeros_like(up_w, dtype=wu_dtype) if need_wu else None
        dw_d = torch.zeros_like(down_w, dtype=wd_dtype) if need_wd else None
        return dx_empty, dw_g, dw_u, dw_d

    dw_down: torch.Tensor | None = None
    if need_wd:
        dw_down = torch.mm(grad_bf16.t(), act)
        if wd_dtype is not torch.bfloat16:
            dw_down = dw_down.to(wd_dtype)

    dx: torch.Tensor | None = dx_accum
    dw_gate: torch.Tensor | None = None
    dw_up: torch.Tensor | None = None
    if need_x or need_wg or need_wu:
        wd_b = down_w if down_w.dtype is torch.bfloat16 else down_w.to(torch.bfloat16)
        d_act = torch.mm(grad_bf16, wd_b)
        dgate, dup = _launch_silu_mul_bwd_sm100(gate, up, d_act)
        del d_act

        if need_wg:
            dw_gate = torch.mm(dgate.t(), x_c)
            if wg_dtype is not torch.bfloat16:
                dw_gate = dw_gate.to(wg_dtype)
        if need_wu:
            dw_up = torch.mm(dup.t(), x_c)
            if wu_dtype is not torch.bfloat16:
                dw_up = dw_up.to(wu_dtype)
        if need_x:
            wg_b = gate_w if gate_w.dtype is torch.bfloat16 else gate_w.to(torch.bfloat16)
            wu_b = up_w if up_w.dtype is torch.bfloat16 else up_w.to(torch.bfloat16)
            if dx_accum is not None:
                torch.addmm(dx_accum, dgate, wg_b, out=dx_accum)
                torch.addmm(dx_accum, dup, wu_b, out=dx_accum)
                dx = dx_accum
            else:
                dx = torch.mm(dgate, wg_b)
                torch.addmm(dx, dup, wu_b, out=dx)
                if x_dtype is not torch.bfloat16:
                    dx = dx.to(x_dtype)
        del dgate, dup

    return dx, dw_gate, dw_up, dw_down


class _Glm5SwiGLUMlpFn(torch.autograd.Function):
    """Fused 0-ULP SwiGLU MLP (shared FP8 act quant fwd + fused SiLU-mul & addmm bwd)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        gate_w: torch.Tensor,
        up_w: torch.Tensor,
        down_w: torch.Tensor,
        use_fp8: bool,
        use_ue8m0: bool,
        down_tp_tree_leaves: int = 1,
    ) -> torch.Tensor:
        need_any_bwd = any(bool(ctx.needs_input_grad[i]) for i in range(4))
        out, gate, up, act = _glm5_swiglu_mlp_fwd_core(
            x_2d,
            gate_w,
            up_w,
            down_w,
            use_fp8=bool(use_fp8),
            use_ue8m0=bool(use_ue8m0),
            save_intermediates=need_any_bwd,
            down_tp_tree_leaves=int(down_tp_tree_leaves),
        )
        ctx.x_dtype = x_2d.dtype
        ctx.wg_dtype = gate_w.dtype
        ctx.wu_dtype = up_w.dtype
        ctx.wd_dtype = down_w.dtype
        ctx.use_fp8 = bool(use_fp8)
        if need_any_bwd:
            assert gate is not None and up is not None and act is not None
            ctx.save_for_backward(x_2d, gate, up, act, gate_w, up_w, down_w)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
        )
        if not any(needs):
            return None, None, None, None, None, None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        x_2d, gate, up, act, gate_w, up_w, down_w = ctx.saved_tensors
        grad_bf16 = (
            grad_output
            if (grad_output.dtype is torch.bfloat16 and grad_output.is_contiguous())
            else grad_output.to(torch.bfloat16).contiguous()
        )
        dx, dw_gate, dw_up, dw_down = _glm5_swiglu_mlp_bwd_core(
            grad_bf16,
            x_2d,
            gate,
            up,
            act,
            gate_w,
            up_w,
            down_w,
            needs=needs,
            x_dtype=ctx.x_dtype,
            wg_dtype=ctx.wg_dtype,
            wu_dtype=ctx.wu_dtype,
            wd_dtype=ctx.wd_dtype,
            use_fp8=bool(ctx.use_fp8),
        )
        return dx, dw_gate, dw_up, dw_down, None, None, None


def _can_fuse_glm5_mlp(mlp: torch.nn.Module, x: torch.Tensor) -> tuple[bool, bool, bool]:
    """Return ``(can_fuse, use_fp8, use_ue8m0)`` when ``mlp`` is safe for fused SwiGLU."""
    if not (x.is_cuda and x.dtype is torch.bfloat16 and is_sm100(x.device)):
        return False, False, True
    if _has_module_hooks(mlp):
        return False, False, True
    gate_m = getattr(mlp, "gate_proj", None)
    up_m = getattr(mlp, "up_proj", None)
    down_m = getattr(mlp, "down_proj", None)
    if gate_m is None or up_m is None or down_m is None:
        return False, False, True
    use_fp8 = bool(getattr(gate_m, "_glm5_fp8_w8a8", False))
    use_ue8m0 = bool(getattr(gate_m, "_glm5_fp8_use_ue8m0", True))
    expected_fn = _glm5_fp8_linear_forward if use_fp8 else _glm5_bf16_linear_forward
    for mod in (gate_m, up_m, down_m):
        if (
            not getattr(mod, "_glm5_invariant_linear", False)
            or getattr(mod, "bias", None) is not None
            or bool(getattr(mod, "_glm5_fp8_w8a8", False)) != use_fp8
            or bool(getattr(mod, "_glm5_fp8_use_ue8m0", True)) != use_ue8m0
            or getattr(mod.forward, "__func__", None) is not expected_fn
            or _has_module_hooks(mod)
        ):
            return False, False, True
    if use_fp8 and not use_ue8m0:
        return False, False, False
    return True, use_fp8, use_ue8m0


def _glm5_mlp_forward(self: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    can_fuse, use_fp8, use_ue8m0 = _can_fuse_glm5_mlp(self, x)
    if can_fuse:
        shape = x.shape
        is_2d = len(shape) == 2
        x_2d = x if (is_2d and x.is_contiguous()) else x.reshape(-1, int(shape[-1])).contiguous()
        gate_w = self.gate_proj.weight
        up_w = self.up_proj.weight
        down_w = self.down_proj.weight
        down_tp_leaves = int(getattr(self.down_proj, "_glm5_tp_tree_leaves", 1))
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (x_2d, gate_w, up_w, down_w)
        ):
            out = _Glm5SwiGLUMlpFn.apply(
                x_2d, gate_w, up_w, down_w, use_fp8, use_ue8m0, down_tp_leaves
            )
        else:
            out, _, _, _ = _glm5_swiglu_mlp_fwd_core(
                x_2d,
                gate_w,
                up_w,
                down_w,
                use_fp8=use_fp8,
                use_ue8m0=use_ue8m0,
                save_intermediates=False,
                down_tp_tree_leaves=down_tp_leaves,
            )
        return out if is_2d else out.view(*shape[:-1], int(out.shape[-1]))
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    act = _glm5_bf16_silu_mul(gate, up)
    return self.down_proj(act)


# ---------------------------------------------------------------------------
# Row / Mask Validation & Interleaved RoPE Cache
# ---------------------------------------------------------------------------


def glm5_right_padded_lengths(
    attention_mask: torch.Tensor | None,
    batch: int,
    tokens: int,
) -> list[int]:
    """Validate canonical dense/right-padded 2D or 4D masks and return sequence lengths."""
    return validate_right_padded_lengths(
        attention_mask,
        batch,
        tokens,
        error_prefix="GLM-5.3 invariant forward",
    )


_right_padded_lengths = glm5_right_padded_lengths


def _resolve_packed_positions(
    position_ids: torch.Tensor | None,
    rows: Any,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Resolve contiguous 1D ``int64`` positions ``[T_valid]`` for packed/padded rows."""
    if position_ids is not None:
        pos = position_ids
        if pos.ndim == 3:
            pos = pos[0] if pos.shape[0] in (3, 4) else pos[:, 0, :]
        if pos.ndim == 2:
            if pos.shape[0] == 1 and rows.batch > 1 and pos.shape[1] == rows.tokens:
                pos = pos.expand(rows.batch, rows.tokens)
            packed = rows.pack(pos)
            return packed.to(device=device, dtype=torch.int64).contiguous()
        if pos.ndim == 1 and int(pos.shape[0]) == rows.valid_tokens:
            return pos.to(device=device, dtype=torch.int64).contiguous()
    # Canonical 0-based per-subsequence positions derived without device sync.
    pieces = [
        torch.arange(length, device=device, dtype=torch.int64)
        for length in rows.lengths
        if length > 0
    ]
    if not pieces:
        return torch.empty((0,), device=device, dtype=torch.int64)
    return torch.cat(pieces, dim=0)


def clear_glm5_rope_cache() -> int:
    """Release cached GPU/CPU interleaved RoPE cos/sin tables and return cleared entry count."""
    with _ROPE_CACHE_LOCK:
        cleared = len(_ROPE_CACHE)
        _ROPE_CACHE.clear()
        return cleared


def _get_glm5_rope_cos_sin_cache(
    device: torch.device,
    *,
    rotary_dim: int,
    rope_theta: float,
    max_position_embeddings: int,
    min_required: int,
) -> torch.Tensor:
    """Return cached GPU FP32 interleaved RoPE ``[cap, rotary_dim]`` table (lazy growth, zero sync)."""
    from invariant_kernel.kernels.glm5.router_rope import glm5_build_rope_cos_sin_cache

    key = (device, int(rotary_dim), float(rope_theta))
    needed = max(1, int(min_required))
    max_pos = max(needed, int(max_position_embeddings))
    with _ROPE_CACHE_LOCK:
        cached = _ROPE_CACHE.get(key)
        if cached is not None and int(cached.shape[0]) >= needed:
            return cached
        aligned_needed = ((needed + _ROPE_GROWTH_STEP - 1) // _ROPE_GROWTH_STEP) * _ROPE_GROWTH_STEP
        cap = min(max_pos, max(_ROPE_INITIAL_CAP, aligned_needed))
        if cached is not None:
            cap = min(max_pos, max(cap, int(cached.shape[0]) + _ROPE_GROWTH_STEP))
        table = glm5_build_rope_cos_sin_cache(
            max_position_embeddings=cap,
            rotary_dim=int(rotary_dim),
            rope_theta=float(rope_theta),
            device=device,
            dtype=torch.float32,
        )
        _ROPE_CACHE[key] = table
        return table


def _cpu_interleaved_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    was_2d = x.ndim == 2
    x_3d = x.unsqueeze(1) if was_2d else x
    half = int(x_3d.shape[-1]) // 2
    cs = cos_sin_cache.index_select(0, positions)
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)
    xf = x_3d.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    out = torch.stack((y0, y1), dim=-1).reshape_as(xf).to(x.dtype)
    return out.squeeze(1) if was_2d else out


def _apply_glm5_interleaved_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    if not x.is_cuda:
        return _cpu_interleaved_rope(x, positions, cos_sin_cache)
    from invariant_kernel.kernels.glm5.router_rope import glm5_interleaved_rope

    return glm5_interleaved_rope(x, positions, cos_sin_cache)


# ---------------------------------------------------------------------------
# DSA Lightning Indexer & Absorbed Sparse MLA Attention
# ---------------------------------------------------------------------------


def _glm5_indexer_weights_proj_forward(
    self: torch.nn.Linear,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if self.bias is not None:
        raise RuntimeError("GLM-5.3 indexer.weights_proj does not admit biases")
    if self.weight.dtype is not torch.float32:
        raise RuntimeError(
            f"GLM-5.3 indexer.weights_proj.weight must remain FP32, got {self.weight.dtype}"
        )
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_cuda:
        return F.linear(x_2d.float(), self.weight.float())
    from invariant_kernel.kernels.glm5.router_rope import glm5_router_logits

    return glm5_router_logits(x_2d, self.weight)


def _cpu_indexer_scores_and_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    *,
    top_k: int,
    sm_scale: float,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    t_q = int(q.shape[0])
    out = torch.full((t_q, int(top_k)), -1, device=q.device, dtype=torch.int32)
    offsets = cu_seqlens.tolist()
    for start, end in zip(offsets, offsets[1:]):
        length = end - start
        if length <= 0:
            continue
        q_doc = q[start:end].float()  # [L, H, D]
        k_doc = k[start:end].float()  # [L, D]
        w_doc = weights_fp32[start:end].float()  # [L, H]
        dots = torch.einsum("ihd,jd->ihj", q_doc, k_doc) * float(sm_scale)
        act = F.relu(dots)
        scores = torch.einsum("ih,ihj->ij", w_doc, act)
        causal = torch.triu(
            torch.ones((length, length), device=q.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        for row_idx in range(length):
            n_vis = row_idx + 1
            if n_vis <= top_k:
                out[start + row_idx, :n_vis] = torch.arange(
                    n_vis, device=q.device, dtype=torch.int32
                )
            else:
                # Deterministic tie-break: (score desc, key asc), canonical ascending output.
                row_scores = scores[row_idx, :n_vis]
                order = sorted(range(n_vis), key=lambda j: (-float(row_scores[j].item()), j))
                selected = sorted(order[:top_k])
                out[start + row_idx, :] = torch.tensor(
                    selected, device=q.device, dtype=torch.int32
                )
    return out


@torch.no_grad()
def _glm5_indexer_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    q_resid: torch.Tensor,
    positions_1d: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    max_seqlen_k: int | None = None,
) -> torch.Tensor:
    """0-ULP ``@torch.no_grad()`` DSA Lightning Indexer returning packed ``[T, top_k]`` int32."""
    t_valid = int(hidden_states.shape[0])
    if t_valid == 0:
        return torch.empty((0, int(self.index_topk)), device=hidden_states.device, dtype=torch.int32)

    q = self.wq_b(q_resid).view(t_valid, int(self.n_heads), int(self.head_dim))
    k_raw = self.wk(hidden_states)
    if hidden_states.is_cuda:
        from invariant_kernel.kernels.glm5.router_rope import glm5_layernorm_fp32

        k = glm5_layernorm_fp32(
            k_raw,
            self.k_norm.weight,
            self.k_norm.bias,
            eps=float(self.k_norm.eps),
            output_dtype=hidden_states.dtype,
        )
    else:
        k = F.layer_norm(
            k_raw.float(),
            (int(self.head_dim),),
            weight=None if self.k_norm.weight is None else self.k_norm.weight.float(),
            bias=None if self.k_norm.bias is None else self.k_norm.bias.float(),
            eps=float(self.k_norm.eps),
        ).to(hidden_states.dtype)

    rope_dim = int(self.qk_rope_head_dim)
    q_rot = _apply_glm5_interleaved_rope(q[..., :rope_dim], positions_1d, cos_sin_cache)
    q[..., :rope_dim].copy_(q_rot)
    k_rot = _apply_glm5_interleaved_rope(k[..., :rope_dim], positions_1d, cos_sin_cache)
    k[..., :rope_dim].copy_(k_rot)

    weights_fp32 = self.weights_proj(hidden_states) * (int(self.n_heads) ** -0.5)
    if not hidden_states.is_cuda:
        return _cpu_indexer_scores_and_topk(
            q,
            k,
            weights_fp32,
            top_k=int(self.index_topk),
            sm_scale=float(self.softmax_scale),
            cu_seqlens=cu_seqlens,
        )

    from invariant_kernel.kernels.glm5.indexer import (
        glm5_indexer_scores_and_topk_contiguous,
    )

    _, topk_indices = glm5_indexer_scores_and_topk_contiguous(
        q,
        k,
        weights_fp32,
        top_k=int(self.index_topk),
        sm_scale=float(self.softmax_scale),
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_k=max_seqlen_k,
        return_scores=False,
    )
    return topk_indices


def _cpu_sparse_mla_forward(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    from invariant_kernel.kernels.glm5.indexer import glm5_unpack_topk_indices_int32

    topk_i32 = glm5_unpack_topk_indices_int32(topk_indices)
    t_valid, num_heads, kv_rank = q_nope.shape
    out = torch.zeros((t_valid, num_heads, kv_rank), device=q_nope.device, dtype=q_nope.dtype)
    offsets = cu_seqlens.tolist()
    for start, end in zip(offsets, offsets[1:]):
        length = end - start
        if length <= 0:
            continue
        q_n = q_nope[start:end].float()  # [L, H, 512]
        q_p = q_pe[start:end].float()  # [L, H, 64]
        kv_doc = kv_latent[start:end].float()  # [L, 576]
        c_doc = kv_doc[:, :kv_rank]  # [L, 512]
        kpe_doc = kv_doc[:, kv_rank:]  # [L, 64]
        scores = (
            torch.einsum("ihr,jr->ihj", q_n, c_doc) + torch.einsum("ihd,jd->ihj", q_p, kpe_doc)
        ) * float(sm_scale)
        idx_doc = topk_i32[start:end]  # [L, K_top]
        allow = torch.zeros((length, length), device=q_nope.device, dtype=torch.bool)
        for i in range(length):
            valid_idx = idx_doc[i][idx_doc[i] >= 0].long()
            valid_idx = valid_idx[valid_idx <= i]
            if valid_idx.numel() > 0:
                allow[i, valid_idx] = True
        scores = scores.masked_fill(~allow.unsqueeze(1), float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        probs = torch.nan_to_num(probs, nan=0.0)
        out[start:end] = torch.einsum("ihj,jr->ihr", probs, c_doc).to(q_nope.dtype)
    return out


class _Glm5QKvAProjFn(torch.autograd.Function):
    """Fused 0-ULP ``(q_a_proj, kv_a_proj_with_mqa)`` sharing ``packed_hidden`` with ``addmm`` backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        qa_w: torch.Tensor,
        kva_w: torch.Tensor,
        qa_fp8: bool,
        qa_ue8m0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if qa_fp8:
            from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward

            w_fp8, w_scale = _extract_fp8_weight_pair(qa_w, use_ue8m0=qa_ue8m0)
            q_a = sm100_fp8_linear_forward(x_2d, w_fp8, w_scale, use_ue8m0=qa_ue8m0)
            del w_fp8, w_scale
        else:
            q_a = glm5_bf16_linear_forward(x_2d, qa_w)
        kv_a = glm5_bf16_linear_forward(x_2d, kva_w)
        if any(bool(ctx.needs_input_grad[i]) for i in range(3)):
            ctx.save_for_backward(x_2d, qa_w, kva_w)
        ctx.x_dtype = x_2d.dtype
        ctx.qa_dtype = qa_w.dtype
        ctx.kva_dtype = kva_w.dtype
        ctx.qa_fp8 = bool(qa_fp8)
        return q_a, kv_a

    @staticmethod
    def backward(ctx: Any, grad_qa: torch.Tensor | None, grad_kva: torch.Tensor | None):
        need_x = bool(ctx.needs_input_grad[0])
        need_qa = bool(ctx.needs_input_grad[1])
        need_kva = bool(ctx.needs_input_grad[2])
        if not (need_x or need_qa or need_kva):
            return None, None, None, None, None
        if (grad_qa is not None and grad_qa.is_cuda) or (grad_kva is not None and grad_kva.is_cuda):
            dev = grad_qa.device if grad_qa is not None else grad_kva.device
            torch.cuda.set_device(dev)
        x_2d, qa_w, kva_w = ctx.saved_tensors
        g_qa = (
            None
            if grad_qa is None
            else (
                grad_qa
                if (grad_qa.dtype is torch.bfloat16 and grad_qa.is_contiguous())
                else grad_qa.to(torch.bfloat16).contiguous()
            )
        )
        g_kva = (
            None
            if grad_kva is None
            else (
                grad_kva
                if (grad_kva.dtype is torch.bfloat16 and grad_kva.is_contiguous())
                else grad_kva.to(torch.bfloat16).contiguous()
            )
        )
        dx: torch.Tensor | None = None
        dw_qa: torch.Tensor | None = None
        dw_kva: torch.Tensor | None = None
        if ctx.qa_fp8 and g_qa is not None and g_qa.is_cuda and is_sm100(g_qa.device):
            dx, dw_qa = sm100_fp8_linear_backward(
                g_qa,
                x_2d,
                qa_w,
                need_x=need_x,
                need_w=need_qa,
                x_dtype=torch.bfloat16,
                w_dtype=ctx.qa_dtype,
            )
            if need_x and g_kva is not None:
                kva_b = kva_w if kva_w.dtype is torch.bfloat16 else kva_w.to(torch.bfloat16)
                if dx is not None:
                    torch.addmm(dx, g_kva, kva_b, out=dx)
                else:
                    dx = torch.mm(g_kva, kva_b)
            if dx is not None and ctx.x_dtype is not torch.bfloat16:
                dx = dx.to(ctx.x_dtype)
        else:
            if need_x:
                if g_qa is not None:
                    qa_b = qa_w if qa_w.dtype is torch.bfloat16 else qa_w.to(torch.bfloat16)
                    dx = torch.mm(g_qa, qa_b)
                if g_kva is not None:
                    kva_b = kva_w if kva_w.dtype is torch.bfloat16 else kva_w.to(torch.bfloat16)
                    if dx is not None:
                        torch.addmm(dx, g_kva, kva_b, out=dx)
                    else:
                        dx = torch.mm(g_kva, kva_b)
                if dx is not None and ctx.x_dtype is not torch.bfloat16:
                    dx = dx.to(ctx.x_dtype)
            if need_qa and g_qa is not None:
                x_b = x_2d if x_2d.dtype is torch.bfloat16 else x_2d.to(torch.bfloat16)
                dw_qa = torch.mm(g_qa.t(), x_b)
                if ctx.qa_dtype is not torch.bfloat16:
                    dw_qa = dw_qa.to(ctx.qa_dtype)
        if need_kva and g_kva is not None:
            x_b = x_2d if x_2d.dtype is torch.bfloat16 else x_2d.to(torch.bfloat16)
            dw_kva = torch.mm(g_kva.t(), x_b)
            if ctx.kva_dtype is not torch.bfloat16:
                dw_kva = dw_kva.to(ctx.kva_dtype)
        return dx, dw_qa, dw_kva, None, None


def _can_fuse_glm5_q_kv_a_proj(attn: torch.nn.Module, x: torch.Tensor) -> tuple[bool, bool, bool]:
    if not (x.is_cuda and x.dtype is torch.bfloat16 and is_sm100(x.device)):
        return False, False, True
    qa_m = getattr(attn, "q_a_proj", None)
    kva_m = getattr(attn, "kv_a_proj_with_mqa", None)
    if qa_m is None or kva_m is None:
        return False, False, True
    qa_fp8 = bool(getattr(qa_m, "_glm5_fp8_w8a8", False))
    qa_ue8m0 = bool(getattr(qa_m, "_glm5_fp8_use_ue8m0", True))
    if qa_fp8 and not qa_ue8m0:
        return False, False, False
    qa_expected = _glm5_fp8_linear_forward if qa_fp8 else _glm5_bf16_linear_forward
    if (
        not getattr(qa_m, "_glm5_invariant_linear", False)
        or getattr(qa_m, "bias", None) is not None
        or getattr(qa_m.forward, "__func__", None) is not qa_expected
        or _has_module_hooks(qa_m)
    ):
        return False, False, True
    if (
        not getattr(kva_m, "_glm5_invariant_linear", False)
        or getattr(kva_m, "bias", None) is not None
        or bool(getattr(kva_m, "_glm5_fp8_w8a8", False))
        or getattr(kva_m.forward, "__func__", None) is not _glm5_bf16_linear_forward
        or _has_module_hooks(kva_m)
    ):
        return False, False, True
    return True, qa_fp8, qa_ue8m0


def _glm5_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any | None = None,
    position_ids: torch.Tensor | None = None,
    prev_topk_indices: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """0-ULP absorbed Sparse MLA + DSA Lightning Indexer / ``IndexShare`` forward."""
    del position_embeddings  # Always use exact GPU FP32 interleaved RoPE cache.
    if past_key_values is not None or kwargs.get("use_cache", False):
        raise RuntimeError("GLM-5.3 invariant training forward is stateless (no KV cache)")

    from .row_metadata import rows_for_layer

    rows = rows_for_layer(hidden_states, attention_mask, kwargs, validator=_right_padded_lengths)
    packed_hidden = rows.pack(hidden_states).contiguous()
    t_valid = int(packed_hidden.shape[0])
    cu = rows.cu_seqlens
    if t_valid == 0:
        from invariant_kernel.kernels.glm5.indexer import glm5_can_pack_topk_uint16

        empty_dtype = torch.uint16 if glm5_can_pack_topk_uint16(0) else torch.int32
        empty_topk = torch.empty(
            (0, int(getattr(self.config, "index_topk", 2048))),
            device=hidden_states.device,
            dtype=empty_dtype,
        )
        return rows.scatter(packed_hidden), None, empty_topk

    positions_1d = _resolve_packed_positions(position_ids, rows, device=packed_hidden.device)
    rope_params = getattr(self.config, "rope_parameters", None) or {}
    rope_theta = float(rope_params.get("rope_theta", GLM5_ROPE_THETA))
    max_pos_cfg = int(getattr(self.config, "max_position_embeddings", GLM5_MAX_POSITION_EMBEDDINGS))
    min_req = max(max(rows.lengths, default=1), rows.tokens) + 1
    if position_ids is not None and not positions_1d.is_cuda and positions_1d.numel() > 0:
        min_req = max(min_req, int(positions_1d.max().item()) + 1)
    cos_sin_cache = _get_glm5_rope_cos_sin_cache(
        packed_hidden.device,
        rotary_dim=int(self.qk_rope_head_dim),
        rope_theta=rope_theta,
        max_position_embeddings=max_pos_cfg,
        min_required=min_req,
    )

    packed_dtype = packed_hidden.dtype
    packed_is_cuda = packed_hidden.is_cuda
    if self.q_lora_rank is None:
        query_states = self.q_proj(packed_hidden)
        q_resid = None
        compressed_kv = self.kv_a_proj_with_mqa(packed_hidden)
    else:
        can_fuse_qkva, qa_fp8, qa_ue8m0 = _can_fuse_glm5_q_kv_a_proj(self, packed_hidden)
        if can_fuse_qkva and torch.is_grad_enabled() and any(
            t.requires_grad
            for t in (packed_hidden, self.q_a_proj.weight, self.kv_a_proj_with_mqa.weight)
        ):
            q_a_out, compressed_kv = _Glm5QKvAProjFn.apply(
                packed_hidden,
                self.q_a_proj.weight,
                self.kv_a_proj_with_mqa.weight,
                qa_fp8,
                qa_ue8m0,
            )
            q_resid = self.q_a_layernorm(q_a_out)
            del q_a_out
        else:
            q_resid = self.q_a_layernorm(self.q_a_proj(packed_hidden))
            compressed_kv = self.kv_a_proj_with_mqa(packed_hidden)
        query_states = self.q_b_proj(q_resid)
    query_states = query_states.view(t_valid, int(self.num_heads), int(self.qk_head_dim))
    q_nope, q_pe = torch.split(
        query_states, [int(self.qk_nope_head_dim), int(self.qk_rope_head_dim)], dim=-1
    )
    del query_states

    c_kv, k_pe = torch.split(
        compressed_kv, [int(self.kv_lora_rank), int(self.qk_rope_head_dim)], dim=-1
    )
    del compressed_kv
    c_kv = self.kv_a_layernorm(c_kv)

    q_pe = _apply_glm5_interleaved_rope(q_pe, positions_1d, cos_sin_cache)
    k_pe = _apply_glm5_interleaved_rope(k_pe, positions_1d, cos_sin_cache)

    max_doc_len = max(rows.lengths, default=0)
    if self.indexer is not None:
        if q_resid is None:
            raise RuntimeError("GLM-5.3 DSA indexer requires q_lora_rank / q_resid")
        ckpt_mode = 0
        ckpt_frame: Any | None = None
        if _can_reuse_checkpoint_indexer(self.indexer):
            ckpt_mode, ckpt_frame = _active_checkpoint_frame()
        cached_topk: torch.Tensor | None = None
        if ckpt_mode == 2 and ckpt_frame is not None:
            cand = _lookup_checkpoint_indexer_topk(ckpt_frame, id(self))
            if (
                cand is not None
                and int(cand.shape[0]) == t_valid
                and cand.device == packed_hidden.device
            ):
                cached_topk = cand
        if cached_topk is not None:
            topk_indices = cached_topk
        else:
            topk_indices = self.indexer(
                packed_hidden,
                q_resid,
                positions_1d,
                cos_sin_cache,
                cu,
                max_seqlen_k=max_doc_len,
            )
            if isinstance(topk_indices, torch.Tensor):
                from invariant_kernel.kernels.glm5.indexer import (
                    glm5_pack_topk_indices_uint16,
                )

                packed_topk = glm5_pack_topk_indices_uint16(
                    topk_indices, max_doc_len=max_doc_len
                )
                del topk_indices
                topk_indices = packed_topk
                if (
                    ckpt_mode == 1
                    and ckpt_frame is not None
                    and not topk_indices.requires_grad
                    and topk_indices.grad_fn is None
                ):
                    _store_checkpoint_indexer_topk(ckpt_frame, id(self), topk_indices)
    else:
        if prev_topk_indices is None:
            raise ValueError(
                "Shared DSA layers require top-k indices from a previous full indexer layer."
            )
        if int(prev_topk_indices.shape[0]) != t_valid:
            raise RuntimeError(
                f"IndexShare prev_topk_indices row mismatch: got {int(prev_topk_indices.shape[0])}, "
                f"expected {t_valid}"
            )
        topk_indices = prev_topk_indices
    del q_resid, positions_1d, cos_sin_cache, packed_hidden

    # Absorbed kv_b_proj in BF16 (differentiable cast preserves FP32 master grads under FSDP2).
    kv_b_w = self.kv_b_proj.weight
    if kv_b_w.dtype is not packed_dtype:
        kv_b_w = kv_b_w.to(packed_dtype)
    kv_b_3d = kv_b_w.view(
        int(self.num_heads),
        int(self.qk_nope_head_dim) + int(self.v_head_dim),
        int(self.kv_lora_rank),
    )
    w_uk, w_uv_raw = torch.split(
        kv_b_3d, [int(self.qk_nope_head_dim), int(self.v_head_dim)], dim=1
    )
    w_uv = w_uv_raw.transpose(-1, -2).contiguous()
    del w_uv_raw, kv_b_3d, kv_b_w

    kv_latent = torch.cat((c_kv, k_pe), dim=-1)
    del c_kv, k_pe
    if packed_is_cuda:
        from invariant_kernel.kernels.glm5.sparse_mla import (
            glm5_mla_absorb_q,
            glm5_mla_project_v,
            glm5_sparse_mla_autograd,
        )

        q_nope_abs = glm5_mla_absorb_q(q_nope, w_uk)
        del q_nope, w_uk
        attn_latent = glm5_sparse_mla_autograd(
            q_nope_abs,
            q_pe if q_pe.is_contiguous() else q_pe.contiguous(),
            kv_latent,
            topk_indices,
            float(self.scaling),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
        )
        del q_nope_abs, q_pe, kv_latent
        attn_v = glm5_mla_project_v(attn_latent, w_uv)
        del attn_latent, w_uv
    else:
        q_nope_abs = torch.einsum("thd,hdr->thr", q_nope.float(), w_uk.float()).to(packed_dtype)
        del q_nope, w_uk
        attn_latent = _cpu_sparse_mla_forward(
            q_nope_abs, q_pe, kv_latent, topk_indices, float(self.scaling), cu
        )
        del q_nope_abs, q_pe, kv_latent
        attn_v = torch.einsum("thr,hrv->thv", attn_latent.float(), w_uv.float()).to(packed_dtype)
        del attn_latent, w_uv

    attn_out = self.o_proj(attn_v.reshape(t_valid, int(self.num_heads) * int(self.v_head_dim)))
    del attn_v
    output = rows.scatter(attn_out)
    del attn_out
    return output, None, topk_indices


# ---------------------------------------------------------------------------
# 0-ULP NoAux-TC FP32 Router & Routed MoE (BF16 + FP8 W8A8, EP=1 & EP>1)
# ---------------------------------------------------------------------------


def _cpu_topk_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    *,
    num_group: int,
    topk_group: int,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    router_logits = F.linear(x_2d.float(), weight.float())
    scores = router_logits.sigmoid()
    scores_for_choice = scores + e_score_correction_bias.float()
    num_experts = int(weight.shape[0])
    if num_group > 1 and topk_group < num_group:
        group_size = num_experts // num_group
        group_scores = (
            scores_for_choice.view(-1, num_group, group_size).topk(2, dim=-1)[0].sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=True)[1]
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, group_idx, True)
        score_mask = (
            group_mask.unsqueeze(-1).expand(-1, num_group, group_size).reshape(-1, num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask, float("-inf"))
    topk_indices = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=True)[1].to(torch.int32)
    topk_weights = scores.gather(1, topk_indices.long())
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights * float(routed_scaling_factor)
    return router_logits, topk_weights, topk_indices


def _glm5_router_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if self.weight.dtype is not torch.float32:
        raise RuntimeError(
            f"GLM-5.3 MoE router weight must remain FP32, got {self.weight.dtype}"
        )
    if self.e_score_correction_bias.dtype is not torch.float32:
        raise RuntimeError(
            f"GLM-5.3 e_score_correction_bias must remain FP32, got {self.e_score_correction_bias.dtype}"
        )
    if not hidden_states.is_cuda:
        return _cpu_topk_router(
            hidden_states,
            self.weight,
            self.e_score_correction_bias,
            num_group=int(self.num_group),
            topk_group=int(self.topk_group),
            top_k=int(self.top_k),
            norm_topk_prob=bool(self.norm_topk_prob),
            routed_scaling_factor=float(self.routed_scaling_factor),
        )
    from invariant_kernel.kernels.glm5.router_rope import glm5_topk_router

    ckpt_mode, ckpt_frame = _active_checkpoint_frame()
    fixed_topk_indices: torch.Tensor | None = None
    top_k = int(self.top_k)
    n_rows = int(hidden_states.numel()) // int(hidden_states.shape[-1])
    if ckpt_mode == 2 and ckpt_frame is not None:
        cand = _lookup_checkpoint_router_topk(ckpt_frame, id(self))
        if (
            cand is not None
            and cand.ndim == 2
            and int(cand.shape[0]) == n_rows
            and int(cand.shape[1]) == top_k
            and cand.device == hidden_states.device
        ):
            fixed_topk_indices = cand.to(dtype=torch.int32).contiguous()

    router_logits, topk_weights, topk_indices = glm5_topk_router(
        hidden_states,
        self.weight,
        self.e_score_correction_bias,
        n_group=int(self.num_group),
        topk_group=int(self.topk_group),
        top_k=top_k,
        norm_topk_prob=bool(self.norm_topk_prob),
        routed_scaling_factor=float(self.routed_scaling_factor),
        fixed_topk_indices=fixed_topk_indices,
    )
    if ckpt_mode == 1 and ckpt_frame is not None:
        _store_checkpoint_router_topk(
            ckpt_frame,
            id(self),
            topk_indices,
            num_experts=int(self.weight.shape[0]),
        )
    return router_logits, topk_weights, topk_indices


class _Glm5Bf16RoutedMoEFn(torch.autograd.Function):
    """0-ULP SM100 BF16 SwiGLU routed MoE forward + QuACK backward (supports E=16/256, H=6144, I=2048)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x if (x.dtype is torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
        w_f32 = (
            topk_weights
            if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        ids_i32 = (
            topk_ids
            if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        geom = infer_geometry(w13_b, w2_b, int(ids_i32.shape[1]))
        ctx.x_dtype = x.dtype
        ctx.w13_dtype = w13.dtype
        ctx.w2_dtype = w2.dtype
        ctx.weights_dtype = topk_weights.dtype

        if int(x_c.shape[0]) >= geom.quack_cutoff:
            out, routed_state = sm100_swiglu_moe_forward_with_state(
                x_c, w13_b, w2_b, w_f32, ids_i32
            )
            ctx.use_state = True
            ctx.expert_offset = routed_state[10]
            ctx.save_for_backward(*routed_state[:10])
            return out

        out = sm100_swiglu_moe_forward(x_c, w13_b, w2_b, w_f32, ids_i32)
        ctx.use_state = False
        ctx.save_for_backward(x_c, w13_b, w2_b, w_f32, ids_i32)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        needs = tuple(bool(ctx.needs_input_grad[i]) for i in range(4))
        if not any(needs):
            return None, None, None, None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        grad_bf16 = (
            grad_output
            if (grad_output.dtype is torch.bfloat16 and grad_output.is_contiguous())
            else grad_output.to(torch.bfloat16).contiguous()
        )
        if ctx.use_state:
            routed_state = [*ctx.saved_tensors, ctx.expert_offset]
            dw_dtype = (
                torch.float32
                if (
                    (needs[1] and ctx.w13_dtype is torch.float32)
                    or (needs[2] and ctx.w2_dtype is torch.float32)
                )
                else torch.bfloat16
            )
            droute_dtype = (
                ctx.weights_dtype
                if ctx.weights_dtype in (torch.bfloat16, torch.float32)
                else torch.float32
            )
            dx, dw13, dw2, droute = sm100_swiglu_moe_backward_from_state(
                routed_state,
                grad_bf16,
                needs=needs,
                dw_dtype=dw_dtype,
                droute_dtype=droute_dtype,
                release_state=True,
            )
        else:
            x_c, w13_b, w2_b, w_f32, ids_i32 = ctx.saved_tensors
            dx, dw13, dw2, droute = sm100_swiglu_moe_backward(
                x_c,
                w13_b,
                w2_b,
                w_f32,
                grad_bf16,
                ids_i32,
                needs=needs,
                dw13_dtype=ctx.w13_dtype,
                dw2_dtype=ctx.w2_dtype,
                direct_accumulation=True,
            )
        if dx is not None and dx.dtype is not ctx.x_dtype:
            dx = dx.to(ctx.x_dtype)
        if dw13 is not None and dw13.dtype is not ctx.w13_dtype:
            dw13 = dw13.to(ctx.w13_dtype)
        if dw2 is not None and dw2.dtype is not ctx.w2_dtype:
            dw2 = dw2.to(ctx.w2_dtype)
        if droute is not None and droute.dtype is not ctx.weights_dtype:
            droute = droute.to(ctx.weights_dtype)
        return dx, dw13, dw2, droute, None


class _SharedMlpWeightsCarrier:
    """Carry unsharded shared-expert weights into ``module.experts(...)`` across FSDP2 hooks."""

    __slots__ = ("gate_w", "up_w", "down_w", "use_fp8", "down_tp_tree_leaves")

    def __init__(
        self,
        gate_w: torch.Tensor,
        up_w: torch.Tensor,
        down_w: torch.Tensor,
        *,
        use_fp8: bool,
        down_tp_tree_leaves: int = 1,
    ) -> None:
        self.gate_w = gate_w
        self.up_w = up_w
        self.down_w = down_w
        self.use_fp8 = bool(use_fp8)
        self.down_tp_tree_leaves = int(down_tp_tree_leaves)


_SHARED_BWD_OVERLAP_LOCK = threading.Lock()
_SHARED_BWD_OVERLAP_CTX: dict[
    torch.device, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]
] = {}


def _get_glm5_shared_bwd_overlap_ctx(
    device: torch.device,
) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
    """Return per-device cached stream & events to overlap shared MLP backward with routed EP."""
    with _SHARED_BWD_OVERLAP_LOCK:
        ctx = _SHARED_BWD_OVERLAP_CTX.get(device)
        if ctx is None:
            with torch.cuda.device(device):
                ctx = (
                    torch.cuda.Stream(device=device),
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                )
            _SHARED_BWD_OVERLAP_CTX[device] = ctx
        return ctx


def glm5_fp8_ep_all2all_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    ep_group: dist.ProcessGroup | None,
    *,
    use_ue8m0: bool = True,
    use_symm_p2p: bool = True,
    shared_gate_w: torch.Tensor | None = None,
    shared_up_w: torch.Tensor | None = None,
    shared_down_w: torch.Tensor | None = None,
    shared_use_fp8: bool = False,
    ep_tree_leaves: int = 0,
    shared_down_tp_tree_leaves: int = 1,
) -> torch.Tensor:
    """Topology-invariant 0-ULP FP8 W8A8 EP All-to-All MoE delegating to ``ep_all2all.py``."""
    from invariant_kernel.kernels.common.moe.ep_all2all import (
        ep_all2all_moe,
        ep_all2all_moe_forward,
    )

    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError("GLM-5.3 FP8 EP All-to-All MoE requires B200/SM100 CUDA tensors")

    x_dtype = x.dtype
    x_c = (
        x
        if (x.dtype is torch.bfloat16 and x.is_contiguous())
        else x.to(torch.bfloat16).contiguous()
    )
    w13_local = w13.to_local() if hasattr(w13, "to_local") else w13
    w2_local = w2.to_local() if hasattr(w2, "to_local") else w2
    w13_b = w13_local if _is_fp8_weight_wrapper(w13_local) else local_expert_bf16(w13)
    w2_b = w2_local if _is_fp8_weight_wrapper(w2_local) else local_expert_bf16(w2)
    w_f32 = (
        topk_weights
        if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    ids_i32 = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )

    leaves = int(ep_tree_leaves)
    native_ep_tree_leaves = leaves if leaves in (4, 8) else 0
    combine_fn = None
    if leaves > 0 and native_ep_tree_leaves == 0:
        from invariant_kernel.kernels.glm5.ep_tree import glm5_combine_k8_ep_tree

        combine_fn = partial(glm5_combine_k8_ep_tree, ep_tree_leaves=leaves)

    has_shared = (
        shared_gate_w is not None
        and shared_up_w is not None
        and shared_down_w is not None
    )
    grad_inputs: tuple[torch.Tensor, ...] = (
        (x_c, w13_b, w2_b, w_f32, shared_gate_w, shared_up_w, shared_down_w)
        if has_shared
        else (x_c, w13_b, w2_b, w_f32)
    )
    need_grad = torch.is_grad_enabled() and any(t.requires_grad for t in grad_inputs)

    shared_mlp_fn = None
    shared_bwd_vjp_fn = None
    shared_bwd_overlap_ctx = None
    shared_bwd_params: tuple[torch.Tensor, ...] = ()
    if has_shared:
        assert (
            shared_gate_w is not None
            and shared_up_w is not None
            and shared_down_w is not None
        )
        sg_ref = shared_gate_w
        su_ref = shared_up_w
        sd_ref = shared_down_w
        sh_fp8 = bool(shared_use_fp8)
        sh_ue8m0 = bool(use_ue8m0)
        sh_tp_leaves = int(shared_down_tp_tree_leaves)

        def _shared_mlp_fn():
            out_s, g_s, u_s, a_s = _glm5_swiglu_mlp_fwd_core(
                x_c.detach(),
                sg_ref.detach(),
                su_ref.detach(),
                sd_ref.detach(),
                use_fp8=sh_fp8,
                use_ue8m0=sh_ue8m0,
                save_intermediates=need_grad,
                down_tp_tree_leaves=sh_tp_leaves,
            )
            if need_grad:
                assert g_s is not None and u_s is not None and a_s is not None
                return out_s, (g_s, u_s, a_s)
            return out_s

        shared_mlp_fn = _shared_mlp_fn
        if need_grad:
            sg_dtype = sg_ref.dtype
            su_dtype = su_ref.dtype
            sd_dtype = sd_ref.dtype

            def _shared_bwd_vjp(
                x_sh: torch.Tensor,
                sg_w: torch.Tensor,
                su_w: torch.Tensor,
                sd_w: torch.Tensor,
                sh_gate: torch.Tensor,
                sh_up: torch.Tensor,
                sh_act: torch.Tensor,
                grad_out: torch.Tensor,
                needs_sh: tuple[bool, ...],
            ) -> tuple[torch.Tensor | None, ...]:
                g_bf16 = (
                    grad_out
                    if (grad_out.dtype is torch.bfloat16 and grad_out.is_contiguous())
                    else grad_out.to(torch.bfloat16).contiguous()
                )
                return _glm5_swiglu_mlp_bwd_core(
                    g_bf16,
                    x_sh,
                    sh_gate,
                    sh_up,
                    sh_act,
                    sg_w,
                    su_w,
                    sd_w,
                    needs=(
                        bool(needs_sh[0]),
                        bool(needs_sh[1]),
                        bool(needs_sh[2]),
                        bool(needs_sh[3]),
                    ),
                    x_dtype=torch.bfloat16,
                    wg_dtype=sg_dtype,
                    wu_dtype=su_dtype,
                    wd_dtype=sd_dtype,
                    use_fp8=sh_fp8,
                )

            shared_bwd_vjp_fn = _shared_bwd_vjp
            shared_bwd_params = (sg_ref, su_ref, sd_ref)
            shared_bwd_overlap_ctx = _get_glm5_shared_bwd_overlap_ctx(x_c.device)

    if need_grad:
        out = ep_all2all_moe(
            x_c,
            w13_b,
            w2_b,
            w_f32,
            ids_i32,
            ep_group=ep_group,
            use_symm_p2p=bool(use_symm_p2p),
            ep_tree_leaves=native_ep_tree_leaves,
            shared_bwd_vjp_fn=shared_bwd_vjp_fn,
            shared_bwd_overlap_ctx=shared_bwd_overlap_ctx,
            shared_bwd_params=shared_bwd_params,
            fp8_w8a8=True,
            fp8_use_ue8m0=bool(use_ue8m0),
            fp8_backward=True,
            combine_fn=combine_fn,
            shared_mlp_fn=shared_mlp_fn,
        )
    else:
        out = ep_all2all_moe_forward(
            x_c,
            w13_b,
            w2_b,
            w_f32,
            ids_i32,
            ep_group=ep_group,
            use_symm_p2p=bool(use_symm_p2p),
            ep_tree_leaves=native_ep_tree_leaves,
            fp8_w8a8=True,
            fp8_use_ue8m0=bool(use_ue8m0),
            combine_fn=combine_fn,
            shared_mlp_fn=shared_mlp_fn,
        )
    return out if out.dtype is x_dtype else out.to(x_dtype)


def _cpu_routed_moe(
    x_flat: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    m, hidden = x_flat.shape
    top_k = int(topk_ids.shape[1])
    inter = int(w2.shape[2])
    out = torch.zeros((m, hidden), device=x_flat.device, dtype=torch.float32)
    xf = x_flat.float()
    w13f = w13.float()
    w2f = w2.float()
    wf = topk_weights.float()
    for t in range(m):
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            if e < 0:
                continue
            gu = F.linear(xf[t : t + 1], w13f[e])
            act = F.silu(gu[:, :inter]) * gu[:, inter:]
            y = F.linear(act, w2f[e]).squeeze(0)
            out[t] = out[t] + y * wf[t, k]
    return out.to(x_flat.dtype)


def _glm5_experts_forward(
    self: torch.nn.Module,
    x_flat: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: Any,
    *,
    ep_group: Any | None = None,
    shared_carrier: _SharedMlpWeightsCarrier | None = None,
) -> torch.Tensor:
    """FSDP2-native routed expert forward invoked via ``module.experts(...)``."""
    weights = topk_weights.tensor if isinstance(topk_weights, Fp32WeightCarrier) else topk_weights
    if weights.dtype is not torch.float32:
        raise RuntimeError(
            f"GLM-5.3 routed experts require FP32 routing weights, got {weights.dtype}"
        )

    num_experts = int(getattr(self, "num_experts", int(self.gate_up_proj.shape[0])))
    ep_size, _, resolved_group = resolve_ep_state(
        self,
        attr_name="_glm5_ep_state_fn",
        num_experts=num_experts,
        label="GLM-5.3",
    )
    active_group = resolved_group if ep_group is None else ep_group
    use_fp8 = bool(getattr(self, "_glm5_fp8_w8a8", False))
    use_ue8m0 = bool(getattr(self, "_glm5_fp8_use_ue8m0", True))
    ep_tree_leaves = int(getattr(self, "_glm5_ep_tree_leaves", 0))

    if not x_flat.is_cuda:
        if ep_size > 1:
            raise RuntimeError("GLM-5.3 EP routed MoE requires SM100 CUDA")
        return _cpu_routed_moe(x_flat, self.gate_up_proj, self.down_proj, weights, topk_ids)

    w13 = self.gate_up_proj.to_local() if hasattr(self.gate_up_proj, "to_local") else self.gate_up_proj
    w2 = self.down_proj.to_local() if hasattr(self.down_proj, "to_local") else self.down_proj

    if ep_size > 1:
        if active_group is None:
            raise RuntimeError(f"GLM-5.3 EP={ep_size} requires non-None ep_group")
        if use_fp8:
            return glm5_fp8_ep_all2all_moe(
                x_flat,
                w13,
                w2,
                weights,
                topk_ids,
                active_group,
                use_ue8m0=use_ue8m0,
                use_symm_p2p=True,
                shared_gate_w=None if shared_carrier is None else shared_carrier.gate_w,
                shared_up_w=None if shared_carrier is None else shared_carrier.up_w,
                shared_down_w=None if shared_carrier is None else shared_carrier.down_w,
                shared_use_fp8=False if shared_carrier is None else shared_carrier.use_fp8,
                ep_tree_leaves=ep_tree_leaves,
                shared_down_tp_tree_leaves=(
                    1 if shared_carrier is None else shared_carrier.down_tp_tree_leaves
                ),
            )
        from invariant_kernel.kernels.common.moe.ep_all2all import (
            ep_all2all_moe,
            ep_all2all_moe_forward,
        )

        native_ep_tree_leaves = ep_tree_leaves if ep_tree_leaves in (4, 8) else 0
        bf16_combine_fn = None
        if ep_tree_leaves > 1 and native_ep_tree_leaves == 0:
            from invariant_kernel.kernels.glm5.ep_tree import glm5_combine_k8_ep_tree

            bf16_combine_fn = partial(glm5_combine_k8_ep_tree, ep_tree_leaves=ep_tree_leaves)

        w13_b = local_expert_bf16(w13)
        w2_b = local_expert_bf16(w2)
        need_grad = torch.is_grad_enabled() and any(
            t.requires_grad for t in (x_flat, w13_b, w2_b, weights)
        )
        if need_grad:
            return ep_all2all_moe(
                x_flat,
                w13_b,
                w2_b,
                weights,
                topk_ids,
                ep_group=active_group,
                use_symm_p2p=True,
                ep_tree_leaves=native_ep_tree_leaves,
                shared_leaves=None,
                combine_fn=bf16_combine_fn,
            )
        return ep_all2all_moe_forward(
            x_flat,
            w13_b,
            w2_b,
            weights,
            topk_ids,
            ep_group=active_group,
            use_symm_p2p=True,
            ep_tree_leaves=native_ep_tree_leaves,
            shared_leaves=None,
            combine_fn=bf16_combine_fn,
        )

    if ep_tree_leaves > 1:
        raise ValueError(
            f"GLM-5.3 canonical ep_tree_leaves={ep_tree_leaves} (> 1) requires EP > 1 FP8 W8A8 "
            "(matching rollout EP == TP > 1); EP == 1 does not silently drop ep_tree_leaves."
        )
    if use_fp8:
        return sm100_fp8_swiglu_moe_autograd(
            x_flat,
            w13,
            w2,
            weights,
            topk_ids,
            use_ue8m0=use_ue8m0,
            fp8_backward=True,
        )

    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (x_flat, w13, w2, weights)
    )
    if need_grad:
        return _Glm5Bf16RoutedMoEFn.apply(x_flat, w13, w2, weights, topk_ids)
    w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
    return sm100_swiglu_moe_forward(
        x_flat if (x_flat.dtype is torch.bfloat16 and x_flat.is_contiguous()) else x_flat.to(torch.bfloat16).contiguous(),
        w13_b,
        w2_b,
        weights,
        topk_ids,
    )


def _glm5_moe_forward(self: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    orig_shape = hidden_states.shape
    x_flat = hidden_states.reshape(-1, int(orig_shape[-1])).contiguous()
    _, topk_weights, topk_indices = self.gate(x_flat)

    shared_mod = self.shared_experts
    if (
        bool(getattr(self.experts, "_glm5_fp8_w8a8", False))
        and x_flat.is_cuda
        and getattr(self.experts.forward, "__func__", None) is _glm5_experts_forward
    ):
        num_experts = int(
            getattr(self.experts, "num_experts", int(self.experts.gate_up_proj.shape[0]))
        )
        ep_size, _, _ = resolve_ep_state(
            self.experts,
            attr_name="_glm5_ep_state_fn",
            num_experts=num_experts,
            label="GLM-5.3",
        )
        if ep_size > 1:
            can_fuse_sh, sh_fp8, sh_ue8m0 = _can_fuse_glm5_mlp(shared_mod, x_flat)
            if can_fuse_sh and (not sh_fp8 or sh_ue8m0):
                carrier = _SharedMlpWeightsCarrier(
                    shared_mod.gate_proj.weight,
                    shared_mod.up_proj.weight,
                    shared_mod.down_proj.weight,
                    use_fp8=sh_fp8,
                    down_tp_tree_leaves=int(
                        getattr(shared_mod.down_proj, "_glm5_tp_tree_leaves", 1)
                    ),
                )
                return self.experts(
                    x_flat,
                    topk_indices,
                    Fp32WeightCarrier(topk_weights),
                    shared_carrier=carrier,
                ).view(orig_shape)

    routed = self.experts(
        x_flat,
        topk_indices,
        Fp32WeightCarrier(topk_weights),
    ).view(orig_shape)
    shared = shared_mod(hidden_states)
    return routed + shared


# ---------------------------------------------------------------------------
# Installer (HF & Shared Core for VeOmni)
# ---------------------------------------------------------------------------


def _glm5_noop_rotary_emb_forward(
    self: torch.nn.Module,
    x: torch.Tensor,
    position_ids: torch.Tensor | None = None,
) -> tuple[None, None]:
    """Skip unused HF/VeOmni rotary_emb computation (GLM-5 attention owns exact GPU RoPE)."""
    del x, position_ids
    return None, None


def glm5_text_model(model: torch.nn.Module) -> torch.nn.Module:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner
    if hasattr(model, "layers"):
        return model
    raise RuntimeError("GLM-5.3 model requires a .model.layers backbone")


_text_model = glm5_text_model
glm5_attention_forward = _glm5_attention_forward


def _is_glm5_bf16_or_fp8_linear(name: str, module: torch.nn.Module) -> bool:
    if not isinstance(module, torch.nn.Linear):
        return False
    cleaned = _normalize_module_name(name)
    # indexer.weights_proj uses FP32 glm5_router_logits; kv_b_proj is absorbed directly.
    if cleaned.endswith(".indexer.weights_proj") or cleaned.endswith(".kv_b_proj"):
        return False
    return True


def install_glm5_hf_forward(
    model: torch.nn.Module,
    *,
    strict: bool = False,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    ep_state_fn: Any | None = None,
    install_hf_row_metadata: bool = True,
    install_output_hooks: bool = True,
    tp_tree_leaves: int = 1,
    ep_tree_leaves: int = 0,
) -> dict[str, int]:
    """Bind 0-ULP GLM-5.3 operators onto an HF or VeOmni ``GlmMoeDsaForCausalLM``.

    Never replaces any ``nn.Parameter`` or mutates checkpoint keys. Works on
    both full 78-layer models (``strict=True``) and Tier-A/tiny models
    (``strict=False``).
    """
    from invariant_kernel.kernels.glm5.ep_tree import (
        SUPPORTED_GLM5_EP_TREE_LEAVES,
        SUPPORTED_GLM5_TREE_LEAVES,
    )

    tp_leaves = int(tp_tree_leaves)
    ep_leaves = int(ep_tree_leaves)
    if tp_leaves not in SUPPORTED_GLM5_TREE_LEAVES:
        raise ValueError(
            f"GLM-5.3 tp_tree_leaves must be in {SUPPORTED_GLM5_TREE_LEAVES}, got {tp_leaves}"
        )
    if ep_leaves not in SUPPORTED_GLM5_EP_TREE_LEAVES:
        raise ValueError(
            f"GLM-5.3 ep_tree_leaves must be in {SUPPORTED_GLM5_EP_TREE_LEAVES}, got {ep_leaves}"
        )

    from .chunked_output import install_chunked_output
    from .row_metadata import install_row_metadata

    text = _text_model(model)
    layers = list(getattr(text, "layers", ()))

    rms_norms: list[torch.nn.Module] = []
    attns: list[torch.nn.Module] = []
    full_indexers: list[torch.nn.Module] = []
    shared_attn_count = 0
    dense_mlps: list[torch.nn.Module] = []
    moes: list[torch.nn.Module] = []

    for module in text.modules():
        if module.__class__.__name__ == "GlmMoeDsaRMSNorm":
            rms_norms.append(module)

    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attns.append(attn)
            indexer = getattr(attn, "indexer", None)
            if indexer is not None:
                full_indexers.append(indexer)
            else:
                shared_attn_count += 1
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            if hasattr(mlp, "experts") and hasattr(mlp, "gate"):
                moes.append(mlp)
            else:
                dense_mlps.append(mlp)

    bad_fp32_params = [
        name
        for name, param in model.named_parameters()
        if is_glm5_fp32_param_name(name) and param.dtype is not torch.float32
    ]
    bad_fp32_buffers = [
        name
        for name, buf in model.named_buffers()
        if name.endswith("e_score_correction_bias") and buf.dtype is not torch.float32
    ]
    if bad_fp32_params or bad_fp32_buffers:
        raise RuntimeError(
            "GLM-5.3 invariant forward requires FP32 router weights, indexer.weights_proj, "
            f"and e_score_correction_bias; non-FP32 tensors: "
            f"params={bad_fp32_params[:8]}, buffers={bad_fp32_buffers[:8]}"
        )

    named_linears = [
        (name, module)
        for name, module in model.named_modules()
        if _is_glm5_bf16_or_fp8_linear(name, module)
    ]

    fp8_count = 0
    bf16_count = 0
    for name, module in named_linears:
        use_fp8 = bool(fp8_w8a8) and glm5_is_fp8_linear_name(name, module.weight.shape)
        if use_fp8:
            module.forward = MethodType(_glm5_fp8_linear_forward, module)
            fp8_count += 1
        else:
            module.forward = MethodType(_glm5_bf16_linear_forward, module)
            bf16_count += 1
        module._glm5_invariant_linear = True
        module._glm5_fp8_w8a8 = use_fp8
        module._glm5_fp8_use_ue8m0 = bool(fp8_use_ue8m0)

    for layer in layers:
        if (
            hasattr(layer, "input_layernorm")
            and hasattr(layer, "post_attention_layernorm")
            and hasattr(layer, "self_attn")
            and hasattr(layer, "mlp")
        ):
            layer.forward = MethodType(_glm5_decoder_layer_forward, layer)
            layer._glm5_invariant_decoder_layer = True

    for norm in rms_norms:
        norm.forward = MethodType(_glm5_rms_norm_forward, norm)
        norm._glm5_invariant_norm = True

    rotary_emb = getattr(text, "rotary_emb", None)
    if rotary_emb is not None:
        rotary_emb.forward = MethodType(_glm5_noop_rotary_emb_forward, rotary_emb)
        rotary_emb._glm5_invariant_rotary_noop = True

    for indexer in full_indexers:
        indexer.weights_proj.forward = MethodType(
            _glm5_indexer_weights_proj_forward, indexer.weights_proj
        )
        indexer.weights_proj._glm5_invariant_fp32_proj = True
        indexer.forward = MethodType(_glm5_indexer_forward, indexer)
        indexer._glm5_invariant_indexer = True

    for attn in attns:
        attn.forward = MethodType(_glm5_attention_forward, attn)
        attn._glm5_invariant_attention = True
        if hasattr(attn, "o_proj"):
            attn.o_proj._glm5_tp_tree_leaves = tp_leaves

    for mlp in dense_mlps:
        mlp.forward = MethodType(_glm5_mlp_forward, mlp)
        mlp._glm5_invariant_mlp = True
        if hasattr(mlp, "down_proj"):
            mlp.down_proj._glm5_tp_tree_leaves = tp_leaves

    for moe in moes:
        moe.gate.forward = MethodType(_glm5_router_forward, moe.gate)
        moe.gate._glm5_invariant_router = True
        moe.shared_experts.forward = MethodType(_glm5_mlp_forward, moe.shared_experts)
        moe.shared_experts._glm5_invariant_mlp = True
        if hasattr(moe.shared_experts, "down_proj"):
            moe.shared_experts.down_proj._glm5_tp_tree_leaves = tp_leaves
        moe.experts.forward = MethodType(_glm5_experts_forward, moe.experts)
        moe.experts._glm5_invariant_experts = True
        moe.experts._glm5_fp8_w8a8 = bool(fp8_w8a8)
        moe.experts._glm5_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        moe.experts._glm5_ep_tree_leaves = ep_leaves
        if ep_state_fn is not None:
            moe.experts._glm5_ep_state_fn = ep_state_fn
        moe.forward = MethodType(_glm5_moe_forward, moe)
        moe._glm5_invariant_moe = True
        moe._glm5_fp8_w8a8 = bool(fp8_w8a8)
        moe._glm5_fp8_use_ue8m0 = bool(fp8_use_ue8m0)

    census = {
        "layers": len(layers),
        "dense_mlp_layers": len(dense_mlps),
        "sparse_moe_layers": len(moes),
        "full_indexer_layers": len(full_indexers),
        "shared_indexer_layers": shared_attn_count,
        "rms_norms": len(rms_norms),
        "bf16_linears": bf16_count,
        "fp8_linears": fp8_count,
        "tp_tree_leaves": tp_leaves,
        "ep_tree_leaves": ep_leaves,
        "fp32_router_weights": sum(
            moe.gate.weight.dtype is torch.float32 for moe in moes
        ),
        "fp32_indexer_weights_proj": sum(
            idx.weights_proj.weight.dtype is torch.float32 for idx in full_indexers
        ),
        "fp32_e_score_correction_bias": sum(
            moe.gate.e_score_correction_bias.dtype is torch.float32 for moe in moes
        ),
    }

    if strict:
        if (
            census["layers"] != GLM5_FULL_LAYERS
            or census["dense_mlp_layers"] != GLM5_FULL_DENSE_LAYERS
            or census["sparse_moe_layers"] != GLM5_FULL_SPARSE_LAYERS
            or census["fp32_router_weights"] != GLM5_FULL_SPARSE_LAYERS
            or census["fp32_e_score_correction_bias"] != GLM5_FULL_SPARSE_LAYERS
            or census["fp32_indexer_weights_proj"] != census["full_indexer_layers"]
        ):
            raise RuntimeError(
                f"GLM-5.3 strict 78-layer operator census mismatch: {census}"
            )

    if install_hf_row_metadata:
        install_row_metadata(text, validator=_right_padded_lengths)
    if install_output_hooks and hasattr(model, "lm_head"):
        install_chunked_output(model)
    preserve_glm5_fp32_params(model)

    if hasattr(model, "config"):
        model.config.use_cache = False

    model._glm5_invariant_installed = True
    model._glm5_fp8_w8a8 = bool(fp8_w8a8)
    model._glm5_operator_census = dict(census)
    return census


__all__ = [
    "GLM5_FULL_DENSE_LAYERS",
    "GLM5_FULL_LAYERS",
    "GLM5_FULL_ROUTED_EXPERTS",
    "GLM5_FULL_SPARSE_LAYERS",
    "GLM5_HIDDEN_SIZE",
    "GLM5_MAX_POSITION_EMBEDDINGS",
    "GLM5_ROPE_DIM",
    "GLM5_ROPE_THETA",
    "GLM5_VOCAB_SIZE",
    "_glm5_attention_forward",
    "_glm5_bf16_linear_forward",
    "_glm5_experts_forward",
    "_glm5_fp8_linear_forward",
    "_glm5_indexer_forward",
    "_glm5_indexer_weights_proj_forward",
    "_glm5_mlp_forward",
    "_glm5_moe_forward",
    "_glm5_rms_norm_forward",
    "_glm5_router_forward",
    "_right_padded_lengths",
    "_text_model",
    "clear_glm5_rope_cache",
    "ensure_meta_glm5_fp32_params",
    "glm5_attention_forward",
    "glm5_bf16_linear_forward",
    "glm5_bf16_linear_into",
    "glm5_fp32_parameters",
    "glm5_fp8_ep_all2all_moe",
    "glm5_head_sm100_linear_with_rowmax_into",
    "glm5_is_fp8_linear_name",
    "glm5_right_padded_lengths",
    "glm5_text_model",
    "install_glm5_hf_forward",
    "is_glm5_fp32_buffer_name",
    "is_glm5_fp32_param_name",
    "is_glm5_fp32_state_name",
    "preserve_glm5_fp32_params",
]
