# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP Inkling-2 Hybrid Local-SWA / Global-Full Text Attention for HF & VeOmni.

Unifies ``Inkling2SlidingAttention`` (40 local layers: static ``k=4`` K/V sconv,
``W=1024``, ``R_SWA=256``, no ``tau``) and ``Inkling2FullAttention`` (8 global layers:
distinct ``(x_q, x_k, x_v)``, dynamic ``k=4`` K/V sconv, ``R_GLOBAL=512``, double-BF16
``tau`` log-scaling with ``config.log_scaling_n_floor``) onto the exact Stage 1
``kernels/inkling2/{sconv,prologue,attention}.py`` 0-ULP cores, with bit-matched pure
PyTorch reference fallbacks for CPU unit testing.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from invariant_kernel.kernels.inkling2.attention import inkling2_attention
from invariant_kernel.kernels.inkling2.attention_cute_sm100 import (
    is_inkling2_cute_sm100_available,
)
from invariant_kernel.kernels.inkling2.prologue import inkling2_attention_prologue
from invariant_kernel.kernels.inkling2.sconv import (
    inkling2_dynamic_sconv_with_proj,
    inkling2_static_sconv_varlen,
)
from invariant_kernel.kernels.inkling2.spec import (
    D as _INKLING2_HEAD_DIM,
    D_REL as _INKLING2_D_REL,
    REL_EXTENT as _INKLING2_REL_EXTENT,
    W_SWA as _INKLING2_W_SWA,
)

from .row_metadata import RowMetadata, current_rows

INKLING2_R_GLOBAL: int = 512
INKLING2_R_SWA: int = 256
INKLING2_C_QK: float = 22.627416997969522
INKLING2_C_REL: float = 8.0
INKLING2_CLIP_EPS: float = 1.0e-6
INKLING2_STATIC_SCONV_SCALE: float = 5.0**-0.5
INKLING2_DYNAMIC_SCONV_SCALE: float = 1.0 / 3.0


def _build_flat_positions(
    rows: RowMetadata | None,
    position_ids: torch.Tensor | None,
    batch: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return ``(flat_positions [T], cu_seqlens [N+1] int32, max_seqlen)``."""
    if rows is not None:
        cu_seqlens = rows.cu_seqlens.to(device=device, dtype=torch.int32)
        max_seqlen = int(max(rows.lengths)) if rows.lengths else 0
        if position_ids is not None:
            pos = position_ids
            if pos.ndim == 3:
                pos = pos[0]
            if pos.ndim == 1 and int(pos.shape[0]) == rows.tokens:
                pos = pos.unsqueeze(0).expand(rows.batch, rows.tokens)
            elif (
                pos.ndim == 2
                and int(pos.shape[0]) == 1
                and int(pos.shape[1]) == rows.tokens
                and rows.batch > 1
            ):
                pos = pos.expand(rows.batch, rows.tokens)
            if pos.ndim == 2 and tuple(pos.shape) == (rows.batch, rows.tokens):
                flat_pos = rows.pack(pos.unsqueeze(-1)).squeeze(-1).to(device=device, dtype=torch.long)
                return flat_pos, cu_seqlens, max_seqlen
        pieces = [torch.arange(length, device=device, dtype=torch.long) for length in rows.lengths]
        flat_pos = torch.cat(pieces, dim=0) if pieces else torch.empty((0,), device=device, dtype=torch.long)
        return flat_pos, cu_seqlens, max_seqlen

    cu_seqlens = torch.arange(0, (batch + 1) * seq_len, seq_len, device=device, dtype=torch.int32)
    if position_ids is not None:
        pos = position_ids[0] if position_ids.ndim == 3 else position_ids
        if pos.ndim == 1 and int(pos.shape[0]) == seq_len and batch > 1:
            pos = pos.unsqueeze(0).expand(batch, seq_len)
        elif (
            pos.ndim == 2
            and int(pos.shape[0]) == 1
            and int(pos.shape[1]) == seq_len
            and batch > 1
        ):
            pos = pos.expand(batch, seq_len)
        flat_pos = pos.reshape(-1).to(device=device, dtype=torch.long)
    else:
        flat_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch, -1).reshape(-1)
    return flat_pos, cu_seqlens, seq_len


def _should_use_otf_rel(
    q_raw: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks_raw: torch.Tensor,
    gate_raw: torch.Tensor,
    *,
    hq: int,
    hkv: int,
    head_dim: int,
    is_sliding: bool,
    window_size: int,
) -> bool:
    """Return True on SM100 BF16 Inkling-2 geometry to run zero-``mRel``/``mDRel`` OTF attention."""
    return bool(
        q_raw.is_cuda
        and is_inkling2_cute_sm100_available(q_raw.device)
        and q_raw.dtype == torch.bfloat16
        and rel_proj.dtype == torch.bfloat16
        and sinks_raw.dtype == torch.bfloat16
        and gate_raw.dtype == torch.bfloat16
        and head_dim == _INKLING2_HEAD_DIM
        and hkv > 0
        and hq > 0
        and (hq % hkv) == 0
        and (hq // hkv) <= 8
        and tuple(rel_proj.shape) == (_INKLING2_D_REL, _INKLING2_REL_EXTENT)
        and (not is_sliding or window_size == _INKLING2_W_SWA)
    )


def inkling2_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor | None = None,
    value_hidden_states: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    relative_distance: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any | None = None,
    cache_offset: int = 0,
    position_ids: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Unified 0-ULP HF/VeOmni forward for ``Inkling2SlidingAttention`` & ``Inkling2FullAttention``."""
    del attention_mask, relative_distance, conv_mask, cache_offset
    if cache is not None or kwargs.get("past_key_values") is not None:
        raise RuntimeError("Inkling-2 invariant HF/VeOmni attention is stateless (cache must be None)")

    from .modeling import (
        inkling2_bf16_linear_forward,
        inkling2_row_parallel_linear_forward,
    )

    if key_hidden_states is None:
        key_hidden_states = hidden_states
    if value_hidden_states is None:
        value_hidden_states = hidden_states

    if position_ids is None:
        position_ids = kwargs.get("position_ids")

    rows: RowMetadata | None = kwargs.get("_inkling2_rows")
    if rows is None:
        rows = current_rows()

    batch, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    flat_pos, cu_seqlens, max_seqlen = _build_flat_positions(
        rows, position_ids, batch, seq_len, device
    )

    if rows is not None:
        x_q = rows.pack(hidden_states)
        x_k = x_q if key_hidden_states is hidden_states else rows.pack(key_hidden_states)
        x_v = x_q if value_hidden_states is hidden_states else rows.pack(value_hidden_states)
    else:
        x_q = hidden_states.reshape(-1, hidden_states.shape[-1])
        x_k = x_q if key_hidden_states is hidden_states else key_hidden_states.reshape(-1, key_hidden_states.shape[-1])
        x_v = x_q if value_hidden_states is hidden_states else value_hidden_states.reshape(-1, value_hidden_states.shape[-1])

    def _call_linear(mod: torch.nn.Linear, inp: torch.Tensor) -> torch.Tensor:
        if getattr(mod, "_inkling2_invariant_linear", False):
            return mod(inp)
        if not inp.is_cuda:
            return F.linear(inp.to(torch.bfloat16), mod.weight.to(device=inp.device, dtype=torch.bfloat16)).to(inp.dtype)
        return inkling2_bf16_linear_forward(inp, mod.weight)

    hq = int(self.num_heads)
    hkv = int(self.num_key_value_heads)
    head_dim = int(self.head_dim)
    is_sliding = bool(getattr(self, "is_sliding", False))
    is_full = not is_sliding
    window_size = int(getattr(self, "sliding_window", None) or 1024)
    softmax_scale = float(getattr(self, "scaling", head_dim**-0.5))
    cfg = self.config

    # 1. Fixed-order BF16 projections (invoked through patched nn.Linear for autograd & FSDP2 hooks)
    q_raw = _call_linear(self.q_proj.linear, x_q).view(-1, hq, head_dim)
    r_raw = _call_linear(self.relative_position_bias.linear, x_q).view(-1, hq, int(cfg.d_rel))
    gate_raw = _call_linear(self.o_proj.gate_proj, x_q).view(-1, hq, head_dim)
    sinks_raw = _call_linear(self.sink_proj, x_q).view(-1, hq)
    k_lin = _call_linear(self.k_proj.linear, x_k)
    v_lin = _call_linear(self.v_proj.linear, x_v)

    # 2. Static (local) or dynamic (full) k=4 ShortConv on K and V
    #    (invoked via mod(...) so FSDP2 FP32 leaf pre/post hooks always unshard/reduce-scatter).
    k_sconv = self.k_proj.sconv
    v_sconv = self.v_proj.sconv
    if hasattr(k_sconv, "weight_proj"):
        if getattr(k_sconv, "_inkling2_invariant_sconv", False):
            k_conv = k_sconv(k_lin, x_k, cu_seqlens=cu_seqlens, head_dim=head_dim)
        else:
            k_conv = inkling2_dynamic_sconv_with_proj(
                k_lin,
                x_k,
                k_sconv.static_weight,
                k_sconv.weight_proj.weight,
                cu_seqlens=cu_seqlens,
                head_dim=head_dim,
            )
        if getattr(v_sconv, "_inkling2_invariant_sconv", False):
            v_conv = v_sconv(v_lin, x_v, cu_seqlens=cu_seqlens, head_dim=head_dim)
        else:
            v_conv = inkling2_dynamic_sconv_with_proj(
                v_lin,
                x_v,
                v_sconv.static_weight,
                v_sconv.weight_proj.weight,
                cu_seqlens=cu_seqlens,
                head_dim=head_dim,
            )
    else:
        if getattr(k_sconv, "_inkling2_invariant_sconv", False):
            k_conv = k_sconv(k_lin, cu_seqlens=cu_seqlens)
        else:
            k_conv = inkling2_static_sconv_varlen(k_lin, k_sconv.conv1d.weight, cu_seqlens=cu_seqlens)
        if getattr(v_sconv, "_inkling2_invariant_sconv", False):
            v_conv = v_sconv(v_lin, cu_seqlens=cu_seqlens)
        else:
            v_conv = inkling2_static_sconv_varlen(v_lin, v_sconv.conv1d.weight, cu_seqlens=cu_seqlens)

    k_conv = k_conv.view(-1, hkv, head_dim)
    v_conv = v_conv.view(-1, hkv, head_dim)

    # 3. Unified Q/K/V/R prologue (L2 clip + weightless V RMSNorm + tau + rel_logits)
    q_scale = self.q_proj.norm.scale
    r_scale = self.relative_position_bias.norm.scale
    rel_proj = self.relative_position_bias.proj
    qk_thresh = float(getattr(cfg, "qk_l2_clip_threshold", INKLING2_C_QK))
    rel_thresh = float(getattr(cfg, "rel_l2_clip_threshold", INKLING2_C_REL))
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    n_floor = int(getattr(cfg, "log_scaling_n_floor", 8192))
    alpha = float(getattr(cfg, "log_scaling_alpha", 0.1))

    use_otf_rel = _should_use_otf_rel(
        q_raw,
        rel_proj,
        sinks_raw,
        gate_raw,
        hq=hq,
        hkv=hkv,
        head_dim=head_dim,
        is_sliding=is_sliding,
        window_size=window_size,
    )
    q_out, k_out, v_out, rel_or_r_eff, _ = inkling2_attention_prologue(
        q_raw,
        k_conv,
        v_conv,
        r_raw,
        q_scale,
        r_scale,
        rel_proj,
        flat_pos,
        is_full_layer=is_full,
        qk_threshold=qk_thresh,
        rel_threshold=rel_thresh,
        clip_eps=INKLING2_CLIP_EPS,
        rms_norm_eps=rms_eps,
        log_scaling_n_floor=n_floor,
        log_scaling_alpha=alpha,
        materialize_rel_logits=(not use_otf_rel),
    )

    # 4. Fixed-region 0-ULP attention + per-token sink + sigmoid gate epilogue
    region_size = INKLING2_R_SWA if is_sliding else INKLING2_R_GLOBAL
    attn_out = inkling2_attention(
        q_out,
        k_out,
        v_out,
        None if use_otf_rel else rel_or_r_eff,
        sinks_raw,
        gate_raw,
        r_eff=rel_or_r_eff if use_otf_rel else None,
        rel_proj=rel_proj if use_otf_rel else None,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        is_local=is_sliding,
        window_size=window_size,
        region_size=region_size,
        softmax_scale=softmax_scale,
    )

    # 5. RowParallel output projection with canonical TP binary-tree leaf replay
    flat_attn = attn_out.reshape(-1, hq * head_dim)
    if getattr(self.o_proj.linear, "_inkling2_invariant_linear", False):
        proj_out = self.o_proj.linear(flat_attn)
    else:
        tp_leaves = int(
            getattr(self.o_proj.linear, "_inkling2_tp_tree_leaves", None)
            or getattr(self, "_inkling2_tp_tree_leaves", 1)
            or 1
        )
        proj_out = inkling2_row_parallel_linear_forward(
            flat_attn,
            self.o_proj.linear.weight,
            tp_tree_leaves=tp_leaves,
        )

    if rows is not None:
        return rows.scatter(proj_out), None
    return proj_out.view(batch, seq_len, -1), None


def inkling2_sliding_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    relative_distance: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any | None = None,
    key_hidden_states: torch.Tensor | None = None,
    value_hidden_states: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Positional-compatible wrapper matching ``Inkling2SlidingAttention.forward``."""
    return inkling2_attention_forward(
        self,
        hidden_states=hidden_states,
        key_hidden_states=key_hidden_states,
        value_hidden_states=value_hidden_states,
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )


def inkling2_full_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    relative_distance: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Positional-compatible wrapper matching ``Inkling2FullAttention.forward``."""
    return inkling2_attention_forward(
        self,
        hidden_states=hidden_states,
        key_hidden_states=key_hidden_states,
        value_hidden_states=value_hidden_states,
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )


__all__ = [
    "INKLING2_C_QK",
    "INKLING2_C_REL",
    "INKLING2_R_GLOBAL",
    "INKLING2_R_SWA",
    "inkling2_attention_forward",
    "inkling2_full_attention_forward",
    "inkling2_sliding_attention_forward",
]
