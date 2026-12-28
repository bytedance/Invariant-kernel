# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Inkling-2 batch-invariant 0-ULP vLLM attention, paged ShortConv state, and custom ops.

Implements stateless, zero-host-sync, CUDA-Graph-safe vLLM V1/V2 attention and
paged ShortConv backends and layer modules for Inkling-2:

* **Local SWA (40L)** (``W=1024``, ``R_SWA=256``, ``KV_TILE=64``, static ``k=4``
  K/V ShortConv) and **Global Full (8L)** (``R_GLOBAL=512``, ``KV_TILE=64``,
  dynamic ``k=4`` K/V ShortConv, full-layer ``tau`` position log-scaling with
  ``n_floor=8192``, ``alpha=0.1``).
* **Direct (unsheared) relative position logits** ``[T, HQ_local, 1024]`` BF16
  (zero chunk-boundary shearing dependence), per-token learned attention sink,
  and sigmoid output gate.
* **Fixed-order BF16 ``qkvr`` & RowParallel ``wo_ud``**: single FP32 K-chain
  (``UMMA_K=16``, zero Split-K) with explicit zero-padding after ``sinks`` so
  both ``q_side`` and full ``qkvr`` output widths are 8-aligned across all TP
  degrees ``{1, 2, 4, 8}``; ``wo_ud`` reduces across TP ranks via canonical
  BF16 binary-tree ``SymmP2P`` AllReduce.
* **``Inkling2InvariantConvState``** paged sliding-window cache (4 packed
  streams ``K, V, ATTN, MLP``) compatible with both vLLM 0.32
  (``get_kv_cache_spec``) and vLLM 0.35 (``get_kv_cache_config``).
* **Opaque custom & splitting ops** registered under ``torch.ops.vllm`` for
  ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` CUDA Graphs:
  ``vllm::inkling2_invariant_attention`` and ``vllm::inkling2_invariant_sconv``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from typing import Any, ClassVar, Optional

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1 import kv_cache_interface as _vllm_kvi
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    get_kv_quant_mode,
)

# vLLM 0.32 exposes FullAttentionSpec / SlidingWindowSpec; vLLM 0.35 uses
# get_kv_cache_config() + {FullAttentionManager,SlidingWindowManager}.layer_config.
FullAttentionSpec = getattr(_vllm_kvi, "FullAttentionSpec", None)
SlidingWindowSpec = getattr(_vllm_kvi, "SlidingWindowSpec", None)

from ..symm_p2p import model_tp_all_reduce_symm
from .config import (
    INKLING2_ATTN_SPLITTING_OP,
    INKLING2_SCONV_SPLITTING_OP,
    _cfg_get,
)

# Stream indices within Inkling2InvariantConvState packed per-head dimension.
K_STREAM: int = 0
V_STREAM: int = 1
ATTN_STREAM: int = 2
MLP_STREAM: int = 3

# Frozen Inkling-2 arithmetic constants (mirroring kernels/inkling2/spec.py).
_R_GLOBAL: int = 512
_R_SWA: int = 256
_W_SWA: int = 1024
_D_REL: int = 16
_REL_EXTENT: int = 1024
_C_QK: float = 22.627416997969522
_C_REL: float = 8.0
_CLIP_EPS: float = 1.0e-6
_RMS_NORM_EPS: float = 1.0e-6
_LOG_SCALING_N_FLOOR: int = 8192
_LOG_SCALING_ALPHA: float = 0.1
_SCONV_KERNEL_SIZE: int = 4


def _use_custom_op(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_cuda or tensor.is_meta or torch.compiler.is_compiling())


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


_INF_M: int = 1 << 60
_SM100_LINEAR_RT: tuple[Any, Any, Any, Any] | None = None

# Calibrated B200 SM100 0-ULP BF16 linear dispatch table for vLLM Inkling-2-Small
# (covers TP={1,2,4,8} fused qkvr/q_side/kv/wo and split projections; 8-aligned N
# eliminates N->64 zero-padding/copy while staying 0-ULP bitwise equal to DeepGEMM).
_INKLING2_VLLM_SM100_DISPATCH_BY_NK: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    # TP=8 fused projections (40 local qkvr=1896, 8 full q_side=1640, k/v=128, wo=4608x768)
    (1896, 4608): (
        (16, "L_64x8_s12_t2_wFirst"),
        (128, "L_64x48_k64_c11_occ2"),
        (256, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (512, "L_128x128_c21_s8_t1_wLast"),
        (1024, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (2048, "Q_256x256_c21_clc_z8N_s6e2"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z16N"),
    ),
    (1640, 4608): (
        (16, "L_64x8_s12_t2_wFirst"),
        (128, "L_64x16_s11_t1"),
        (256, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (512, "L_128x128_c21_s8_t1_wLast"),
        (1024, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z16N"),
    ),
    (128, 4608): (
        (128, "L_64x16_s11_t1"),
        (1024, "L_sw_128x64_c21_wFirst_xLast"),
        (4096, "LT_128x96_k64_c21_e32_es3_t8"),
        (8192, "L_128x128_c21_s8_t1_wLast"),
        (_INF_M, "Q_256x128_c21_clc_s8e2_wLast"),
    ),
    (4608, 768): (
        (64, "L_64x48_k64_c11_occ2"),
        (128, "L_sw_128x64_c21_wFirst_xLast"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (512, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (2048, "Q_256x128_c21_clc_s8e2_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z4M_s6e2_wLast"),
    ),
    # TP=4 fused projections
    (3792, 4608): (
        (16, "L_64x8_s12_t2_wFirst"),
        (128, "L_64x48_k64_c11_occ2"),
        (256, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (1024, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    ),
    (3280, 4608): (
        (16, "L_64x8_s12_t2_wFirst"),
        (128, "L_64x48_k64_c11_occ2"),
        (256, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z16N"),
    ),
    (256, 4608): (
        (128, "L_64x16_s11_t1"),
        (1024, "L_sw_128x64_c21_wFirst_xLast"),
        (4096, "LT_128x96_k64_c21_e32_es3_t8"),
        (_INF_M, "Q_256x128_c21_clc_s8e2_wLast"),
    ),
    (4608, 1536): (
        (64, "L_64x48_k64_c11_occ2"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (1024, "Q_256x128_c21_clc_s8e2_wLast"),
        (_INF_M, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    ),
    # TP=2 fused projections
    (7576, 4608): (
        (16, "L_64x16_s11_t1"),
        (64, "L_sw_128x64_c21_wFirst_xLast"),
        (128, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (512, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    ),
    (6552, 4608): (
        (16, "L_64x16_s11_t1"),
        (64, "L_sw_128x64_c21_wFirst_xLast"),
        (128, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (512, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z16N"),
    ),
    (512, 4608): (
        (128, "L_64x16_s11_t1"),
        (1024, "L_sw_128x64_c21_wFirst_xLast"),
        (4096, "Q_256x256_c21_clc_z8N_s6e2"),
        (_INF_M, "Q_256x256_c21_clc_z16H"),
    ),
    (4608, 3072): (
        (64, "L_64x48_k64_c11_occ2"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (1024, "Q_256x128_c21_clc_s8e2_wLast"),
        (_INF_M, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    ),
    # TP=1 fused & split projections
    (15152, 4608): (
        (16, "L_64x16_s11_t1"),
        (64, "L_sw_128x64_c21_wFirst_xLast"),
        (128, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (512, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z16H"),
    ),
    (13104, 4608): (
        (16, "L_64x16_s11_t1"),
        (64, "L_sw_128x64_c21_wFirst_xLast"),
        (128, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (512, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (8192, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z16N"),
    ),
    (1024, 4608): (
        (64, "L_64x16_s11_t1"),
        (128, "L_128x64_c21_s9_t8"),
        (512, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (1024, "L_128x128_c21_s8_t1_wLast"),
        (2048, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (4096, "Q_256x256_c21_clc_z8N_s6e2"),
        (16384, "dg_nk"),
        (_INF_M, "Q_256x256_c21_clc_z16H"),
    ),
    (4608, 6144): (
        (8, "L_64x8_s12_t2_wFirst"),
        (64, "L_64x48_k64_c11_occ2"),
        (128, "L_128x64_c21_s9_t8"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (512, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (1024, "Q_256x256_c21_clc_z8N_s6e2"),
        (8192, "dg_nk"),
        (16384, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (32768, "Q_256x256_c21_clc_z16N"),
        (_INF_M, "Q_256x256_c21_clc_z16H"),
    ),
}


def _get_sm100_linear_rt() -> tuple[Any, Any, Any, Any]:
    global _SM100_LINEAR_RT
    if _SM100_LINEAR_RT is None:
        from invariant_kernel.kernels.common.arch import is_sm100
        from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
            make_deep_gemm_loader,
        )
        from invariant_kernel.kernels.common.linear.sm100_core import (
            run_sm100_spec_into,
            select_bucket_spec,
        )

        dg_loader = make_deep_gemm_loader(
            required_version=None,
            consumer_label="vLLM Inkling-2 SM100 BF16 linear",
            allow_vllm_vendored=True,
            require_bf16_gemm_nt=True,
            track_sys_modules=False,
        )
        _SM100_LINEAR_RT = (is_sm100, run_sm100_spec_into, select_bucket_spec, dg_loader)
    return _SM100_LINEAR_RT


def _bf16_linear_fixed_cuda(x_2d: torch.Tensor, weight_2d: torch.Tensor) -> torch.Tensor:
    """Execute 0-ULP single-K-chain BF16 linear on SM100 via calibrated CuTe/DeepGEMM specs."""
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(weight_2d.shape[0])
    if (n, k) in _INKLING2_VLLM_SM100_DISPATCH_BY_NK and m > 0:
        is_sm100, run_sm100_spec_into, select_bucket_spec, dg_loader = _get_sm100_linear_rt()
        if is_sm100(x_2d.device):
            x_c = (
                x_2d
                if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
                else x_2d.to(torch.bfloat16).contiguous()
            )
            w_c = (
                weight_2d
                if (weight_2d.dtype is torch.bfloat16 and weight_2d.is_contiguous())
                else weight_2d.to(device=x_c.device, dtype=torch.bfloat16).contiguous()
            )
            if (x_c.data_ptr() & 15) != 0:
                x_c = x_c.clone(memory_format=torch.contiguous_format)
            if (w_c.data_ptr() & 15) != 0:
                w_c = w_c.clone(memory_format=torch.contiguous_format)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
            spec = select_bucket_spec(m, n, k, _INKLING2_VLLM_SM100_DISPATCH_BY_NK)
            run_sm100_spec_into(x_c, w_c, out, spec=spec, load_deep_gemm_fn=dg_loader)
            return out

    from invariant_kernel.kernels.inkling2.router import inkling2_bf16_linear

    return inkling2_bf16_linear(x_2d, weight_2d)


# ---------------------------------------------------------------------------
# Paged Attention Metadata & Backend (FULL + PIECEWISE CG safe, zero host sync)
# ---------------------------------------------------------------------------


@dataclass
class Inkling2InvariantAttentionMetadata(AttentionMetadata):
    """View-only per-step metadata for Inkling-2 paged local SWA & global full attention."""

    num_actual_tokens: int
    num_reqs: int
    max_query_len: int
    max_seq_len: int
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor


class Inkling2InvariantMetadataBuilder(
    AttentionMetadataBuilder[Inkling2InvariantAttentionMetadata]
):
    """Stateless, zero-host-sync metadata builder supporting FULL & PIECEWISE CG."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Inkling2InvariantAttentionMetadata:
        del common_prefix_len, fast_build
        num_reqs = int(common_attn_metadata.num_reqs)
        return Inkling2InvariantAttentionMetadata(
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            num_reqs=num_reqs,
            max_query_len=int(common_attn_metadata.max_query_len),
            max_seq_len=int(common_attn_metadata.max_seq_len),
            block_table=common_attn_metadata.block_table_tensor[:num_reqs],
            seq_lens=common_attn_metadata.seq_lens[:num_reqs],
            query_start_loc=common_attn_metadata.query_start_loc[: num_reqs + 1],
            slot_mapping=common_attn_metadata.slot_mapping,
        )


class _Inkling2InvariantAttentionImpl(AttentionImplBase):
    """Placeholder impl; actual execution runs through ``vllm::inkling2_invariant_attention``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError(
            "Inkling-2 invariant attention executes via vllm::inkling2_invariant_attention."
        )


class Inkling2InvariantAttentionBackend(AttentionBackend):
    """vLLM AttentionBackend for Inkling-2 BF16 paged local SWA & global full KV caches."""

    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16"]
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name() -> str:
        return "INKLING2_INVARIANT_ATTENTION"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        del kv_cache_spec
        return [16, 32, 64, 128, 256]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [64, 128]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type[AttentionImplBase]:
        return _Inkling2InvariantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Inkling2InvariantMetadataBuilder]:
        return Inkling2InvariantMetadataBuilder


# ---------------------------------------------------------------------------
# Paged ShortConv State (InklingConvState-compatible across vLLM 0.32 & 0.35)
# ---------------------------------------------------------------------------


@dataclass
class Inkling2InvariantSconvMetadata(AttentionMetadata):
    """Per-step paged ShortConv metadata (CUDA-Graph safe, zero host sync)."""

    block_table: torch.Tensor  # [num_reqs, max_blocks]
    slot_mapping: torch.Tensor  # [T] int64 (-1 for padding tokens)
    seq_idx: torch.Tensor  # [T] int32 token -> request index
    query_start: torch.Tensor  # [T] int32 first token row of each token's request


class Inkling2InvariantSconvMetadataBuilder(
    AttentionMetadataBuilder[Inkling2InvariantSconvMetadata]
):
    """Persistent-buffer metadata builder for paged Inkling-2 ShortConv state."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        max_num_tokens = int(
            getattr(
                getattr(vllm_config, "scheduler_config", None),
                "max_num_batched_tokens",
                8192,
            )
            or 8192
        )
        self.seq_idx_buffer = torch.empty(max_num_tokens, dtype=torch.int32, device=device)
        self.query_start_buffer = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Inkling2InvariantSconvMetadata:
        del common_prefix_len, fast_build
        num_reqs = int(common_attn_metadata.num_reqs)
        num_actual_tokens = int(common_attn_metadata.num_actual_tokens)
        num_padded_tokens = int(common_attn_metadata.slot_mapping.shape[0])
        if num_padded_tokens > int(self.seq_idx_buffer.shape[0]):
            dev = common_attn_metadata.slot_mapping.device
            self.seq_idx_buffer = torch.empty(
                num_padded_tokens, dtype=torch.int32, device=dev
            )
            self.query_start_buffer = torch.empty(
                num_padded_tokens, dtype=torch.int32, device=dev
            )
        from invariant_kernel.kernels.inkling2.sconv import (
            fill_sconv_seq_metadata_inkling2,
        )

        fill_sconv_seq_metadata_inkling2(
            common_attn_metadata.query_start_loc,
            num_reqs,
            num_actual_tokens,
            self.seq_idx_buffer,
            self.query_start_buffer,
            num_padded_tokens,
        )
        return Inkling2InvariantSconvMetadata(
            block_table=common_attn_metadata.block_table_tensor[:num_reqs],
            slot_mapping=common_attn_metadata.slot_mapping[:num_padded_tokens],
            seq_idx=self.seq_idx_buffer[:num_padded_tokens],
            query_start=self.query_start_buffer[:num_padded_tokens],
        )


class _Inkling2InvariantSconvImpl(AttentionImplBase):
    """Placeholder impl; ShortConv executes via custom splitting ops."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError(
            "Inkling-2 ShortConv executes via vllm::inkling2_invariant_sconv and "
            "vllm::inkling2_invariant_attention."
        )


class Inkling2InvariantSconvBackend(AttentionBackend):
    """Custom backend managing Inkling-2's sliding-window paged ShortConv state."""

    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16"]
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name() -> str:
        return "INKLING2_INVARIANT_SCONV"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type[AttentionImplBase]:
        return _Inkling2InvariantSconvImpl

    @staticmethod
    def get_builder_cls() -> type[Inkling2InvariantSconvMetadataBuilder]:
        return Inkling2InvariantSconvMetadataBuilder


def _normalize_sconv_cache(
    kv_cache: torch.Tensor,
    num_kv_heads: int,
    head_size: int,
) -> torch.Tensor:
    """Normalize bound conv cache tensor to ``[num_blocks, H_kv, block_size, D_packed]``."""
    view = kv_cache
    if view.ndim == 5:
        if int(view.shape[0]) in (1, 2):
            view = view[0]
        elif int(view.shape[1]) in (1, 2):
            view = view[:, 0]
    if view.ndim != 4:
        raise RuntimeError(
            f"Expected 4D [num_blocks, H_kv, block_size, D_packed] conv cache, "
            f"got shape {tuple(kv_cache.shape)}"
        )
    if int(view.shape[3]) != head_size:
        raise RuntimeError(
            f"Expected conv cache head_size={head_size}, got {tuple(view.shape)}"
        )
    if int(view.shape[1]) != num_kv_heads and int(view.shape[2]) == num_kv_heads:
        view = view.transpose(1, 2)
    if int(view.shape[1]) != num_kv_heads:
        raise RuntimeError(
            f"Expected conv cache num_kv_heads={num_kv_heads}, got {tuple(view.shape)}"
        )
    if view.dtype is not torch.bfloat16:
        raise RuntimeError(
            f"Inkling-2 conv cache must be torch.bfloat16, got {view.dtype}"
        )
    return view


class Inkling2InvariantConvState(nn.Module, AttentionLayerBase):
    """Per-layer paged ShortConv state cache (``InklingConvState`` layout, ``replicate_hidden=True``).

    Packs all 4 BF16 conv streams head-major per KV head:
      ``K: [0, head_dim)``, ``V: [head_dim, 2*head_dim)``,
      ``ATTN: [2*head_dim, 2*head_dim + hidden_per_head)``,
      ``MLP: [2*head_dim + hidden_per_head, 2*head_dim + 2*hidden_per_head)``,
    padded to the next power of 2 (at TP=8: ``raw=9472 -> D_packed=16384``).
    """

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        kernel_size: int,
        tp_size: int,
        vllm_config: VllmConfig,
        prefix: str,
        replicate_hidden: bool = True,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.impl = _Inkling2InvariantSconvImpl()
        self.kv_cache = torch.tensor([])

        if num_kv_heads % tp_size != 0:
            raise ValueError(
                f"Inkling2InvariantConvState requires num_kv_heads ({num_kv_heads}) "
                f"divisible by tp_size ({tp_size})"
            )
        self.num_kv_heads = num_kv_heads // tp_size
        self.num_heads = self.num_kv_heads
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)
        self.replicate_hidden = bool(replicate_hidden)

        divisor = self.num_kv_heads if self.replicate_hidden else num_kv_heads
        if self.hidden_size % divisor != 0:
            raise ValueError(
                f"Inkling2InvariantConvState hidden_size={self.hidden_size} must be "
                f"divisible by {divisor}"
            )
        hidden_per_head = self.hidden_size // divisor
        raw_head_size = 2 * self.head_dim + 2 * hidden_per_head
        self.head_size = 1 << (raw_head_size - 1).bit_length()
        self.sliding_window = int(kernel_size)
        self.block_size = int(kernel_size)
        self.stream_ranges: tuple[tuple[int, int], ...] = (
            (0, self.head_dim),  # K_STREAM
            (self.head_dim, self.head_dim),  # V_STREAM
            (2 * self.head_dim, hidden_per_head),  # ATTN_STREAM
            (2 * self.head_dim + hidden_per_head, hidden_per_head),  # MLP_STREAM
        )

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate Inkling-2 conv_state layer name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = _normalize_sconv_cache(kv_cache, self.num_kv_heads, self.head_size)

    @property
    def cache_block_size(self) -> int:
        if self.kv_cache.numel() > 0:
            return int(self.kv_cache.shape[2])
        return self.block_size

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2InvariantSconvBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        del vllm_config
        if SlidingWindowSpec is None:
            raise RuntimeError(
                "vLLM >= 0.35 uses get_kv_cache_config() instead of get_kv_cache_spec()."
            )
        return SlidingWindowSpec(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,
            dtype=torch.bfloat16,
            kv_quant_mode=get_kv_quant_mode("bfloat16"),
            sliding_window=self.sliding_window,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> Any:
        """vLLM 0.35 ``KVCacheLayerConfig`` compatibility hook."""
        del vllm_config
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,
            dtype=torch.bfloat16,
        )
        return getattr(SlidingWindowManager, "layer_config")(
            spec, sliding_window=self.sliding_window
        )

    def run_static_sconv(
        self,
        stream_id: int,
        x: torch.Tensor,
        weight: torch.Tensor,
        positions: torch.Tensor,
        addend: torch.Tensor | None,
        residual: torch.Tensor | None,
        out: torch.Tensor,
        conv_metadata: Inkling2InvariantSconvMetadata | None,
    ) -> None:
        if x.shape[0] == 0:
            return
        if conv_metadata is None or self.kv_cache.numel() == 0:
            # Dummy profile run (unbound cache): skip conv, preserve FP32 residual update.
            if addend is not None:
                acc = addend.to(torch.float32)
                if residual is not None:
                    acc = residual.to(torch.float32) + acc
                y = (acc + x.to(addend.dtype).to(torch.float32)).to(addend.dtype)
            else:
                y = x.to(out.dtype)
            out.copy_(y)
            return

        offset, width = self.stream_ranges[int(stream_id)]
        from invariant_kernel.kernels.inkling2.sconv import inkling2_static_sconv_paged

        inkling2_static_sconv_paged(
            x,
            weight,
            self.kv_cache,
            positions,
            conv_metadata.block_table,
            conv_metadata.seq_idx,
            conv_metadata.slot_mapping,
            conv_metadata.query_start,
            offset,
            width,
            addend=addend,
            residual=residual,
            out=out,
        )

    def forward(self) -> None:
        return None


def _split_attn_kv_cache(
    kv_cache: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize vLLM's bound KV cache into ``(key_cache, value_cache)`` of shape ``[B, N, H_kv, D]``."""
    if kv_cache.dtype is not torch.bfloat16:
        raise RuntimeError(
            f"Inkling-2 batch-invariant KV cache must be torch.bfloat16, got {kv_cache.dtype}"
        )
    if kv_cache.ndim == 5:
        if int(kv_cache.shape[0]) == 2:
            k_c, v_c = kv_cache[0], kv_cache[1]
        elif int(kv_cache.shape[1]) == 2:
            k_c, v_c = kv_cache[:, 0], kv_cache[:, 1]
        else:
            raise RuntimeError(f"Unexpected 5D KV cache shape {tuple(kv_cache.shape)}")
        if int(k_c.shape[2]) != num_kv_heads and int(k_c.shape[1]) == num_kv_heads:
            k_c = k_c.transpose(1, 2)
            v_c = v_c.transpose(1, 2)
    elif kv_cache.ndim == 4 and int(kv_cache.shape[-1]) == 2 * head_dim:
        view = kv_cache
        if int(view.shape[1]) == num_kv_heads and int(view.shape[2]) != num_kv_heads:
            view = view.transpose(1, 2)
        k_c, v_c = view.split(head_dim, dim=-1)
    else:
        raise RuntimeError(
            f"Unexpected Inkling-2 KV cache shape {tuple(kv_cache.shape)} "
            f"(expected [2, B, N, {num_kv_heads}, {head_dim}] or [B, {num_kv_heads}, N, {2 * head_dim}])"
        )
    if int(k_c.shape[2]) != num_kv_heads or int(k_c.shape[3]) != head_dim:
        raise RuntimeError(
            f"Normalized KV cache mismatch: got {tuple(k_c.shape)}, "
            f"expected [B, N, {num_kv_heads}, {head_dim}]"
        )
    return k_c, v_c


def _assert_sm100_cute_paged_eligible(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    r_eff: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    layer_name: str,
    region_size: int,
    window_size: int,
    is_local: bool,
) -> None:
    """Fail closed on SM100 CUDA when paged attention cannot dispatch to CuTe."""
    if not q.is_cuda:
        return
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.inkling2.attention_cute_sm100 import (
        can_use_inkling2_cute_paged,
    )

    if not is_sm100(q.device):
        return
    if not can_use_inkling2_cute_paged(
        q,
        key_cache,
        value_cache,
        rel_logits,
        sinks,
        gate,
        r_eff=r_eff,
        rel_proj=rel_proj,
        region_size=region_size,
        window_size=window_size,
        is_local=is_local,
    ):
        raise RuntimeError(
            "Inkling2InvariantAttention on SM100 requires native CuTe paged attention "
            "and refuses silent Triton fallback: "
            f"layer={layer_name!r}, is_local={is_local}, "
            f"region_size={region_size}, window_size={window_size}, "
            f"q_shape={tuple(q.shape)}, key_cache_shape={tuple(key_cache.shape)}, "
            f"rel_logits_shape={None if rel_logits is None else tuple(rel_logits.shape)}, "
            f"r_eff_shape={None if r_eff is None else tuple(r_eff.shape)}, "
            f"rel_proj_shape={None if rel_proj is None else tuple(rel_proj.shape)}, "
            f"dtypes=(q={q.dtype}, k={key_cache.dtype}, v={value_cache.dtype}, "
            f"rel={None if rel_logits is None else rel_logits.dtype}, "
            f"r_eff={None if r_eff is None else r_eff.dtype}, "
            f"rel_proj={None if rel_proj is None else rel_proj.dtype}, "
            f"sinks={sinks.dtype}, gate={None if gate is None else gate.dtype})."
        )


# ---------------------------------------------------------------------------
# Opaque Custom & Splitting Ops (VLLM_COMPILE mode=3 + FULL_AND_PIECEWISE)
# ---------------------------------------------------------------------------


def _inkling2_bf16_linear_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    out_shape = (*hidden_states.shape[:-1], int(weight.shape[0]))
    if hidden_states.numel() == 0:
        return hidden_states.new_empty(out_shape, dtype=torch.bfloat16)
    if not hidden_states.is_cuda:
        return F.linear(
            hidden_states.to(torch.float32), weight.to(torch.float32)
        ).to(torch.bfloat16)
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    out_2d = _bf16_linear_fixed_cuda(x_2d, weight)
    return out_2d.view(out_shape)


def _inkling2_bf16_linear_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return hidden_states.new_empty(
        (*hidden_states.shape[:-1], weight.shape[0]),
        dtype=torch.bfloat16,
    )


def _inkling2_dynamic_tap_proj_impl(
    x_in: torch.Tensor,
    weight_proj: torch.Tensor,
) -> torch.Tensor:
    out_shape = (*x_in.shape[:-1], int(weight_proj.shape[0]))
    if x_in.numel() == 0:
        return x_in.new_empty(out_shape, dtype=torch.bfloat16)
    from invariant_kernel.kernels.inkling2.sconv import inkling2_dynamic_tap_proj

    return inkling2_dynamic_tap_proj(x_in, weight_proj)


def _inkling2_dynamic_tap_proj_fake(
    x_in: torch.Tensor,
    weight_proj: torch.Tensor,
) -> torch.Tensor:
    return x_in.new_empty(
        (*x_in.shape[:-1], weight_proj.shape[0]),
        dtype=torch.bfloat16,
    )


def _inkling2_tp_all_reduce_impl(
    hidden_states: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    return model_tp_all_reduce_symm(
        hidden_states, int(tp_size), model_label="Inkling-2"
    )


def _inkling2_tp_all_reduce_fake(
    hidden_states: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    del tp_size
    return torch.empty_like(hidden_states)


def _inkling2_log_scaling_tau_impl(
    positions: torch.Tensor,
    n_floor: int,
    alpha: float,
) -> torch.Tensor:
    pos_1d = positions.reshape(-1)
    if pos_1d.numel() == 0:
        return torch.empty((0,), dtype=torch.float32, device=positions.device)
    from invariant_kernel.kernels.inkling2.prologue import compute_log_scaling_tau

    return compute_log_scaling_tau(pos_1d, n_floor=int(n_floor), alpha=float(alpha))


def _inkling2_log_scaling_tau_fake(
    positions: torch.Tensor,
    n_floor: int,
    alpha: float,
) -> torch.Tensor:
    del n_floor, alpha
    return torch.empty(
        (positions.numel(),), dtype=torch.float32, device=positions.device
    )


def _inkling2_invariant_attention_impl(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    positions: torch.Tensor,
    k_dyn: Optional[torch.Tensor],
    v_dyn: Optional[torch.Tensor],
    tau: Optional[torch.Tensor],
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    forward_context = get_forward_context()
    resolved_name = _resolve_layer_name(layer_name)
    attn_layer = forward_context.no_compile_layers[resolved_name]
    attn_md_map = forward_context.attn_metadata
    attn_md = (
        attn_md_map.get(resolved_name)
        if isinstance(attn_md_map, dict)
        else attn_md_map
    )
    conv_name = attn_layer.conv_state.layer_name
    conv_md = (
        attn_md_map.get(conv_name)
        if isinstance(attn_md_map, dict)
        else None
    )
    slot_map = getattr(forward_context, "slot_mapping", None)
    attn_slots = (
        slot_map[resolved_name]
        if isinstance(slot_map, dict) and resolved_name in slot_map
        else (None if attn_md is None else attn_md.slot_mapping)
    )
    attn_layer.run_attention(
        q,
        r,
        k,
        v,
        gate,
        sinks,
        positions,
        k_dyn,
        v_dyn,
        tau,
        output,
        attn_metadata=attn_md,
        conv_metadata=conv_md,
        slot_mapping=attn_slots,
    )


def _inkling2_invariant_attention_fake(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    positions: torch.Tensor,
    k_dyn: Optional[torch.Tensor],
    v_dyn: Optional[torch.Tensor],
    tau: Optional[torch.Tensor],
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del q, r, k, v, gate, sinks, positions, k_dyn, v_dyn, tau, output, layer_name
    return None


def _inkling2_invariant_sconv_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    addend: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    out: torch.Tensor,
    stream_id: int,
    conv_layer_name: LayerNameType,
) -> None:
    forward_context = get_forward_context()
    resolved_name = _resolve_layer_name(conv_layer_name)
    conv_state = forward_context.no_compile_layers[resolved_name]
    attn_md_map = forward_context.attn_metadata
    conv_md = (
        attn_md_map.get(resolved_name)
        if isinstance(attn_md_map, dict)
        else None
    )
    conv_state.run_static_sconv(
        int(stream_id),
        x,
        weight,
        positions,
        addend,
        residual,
        out,
        conv_metadata=conv_md,
    )


def _inkling2_invariant_sconv_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    addend: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    out: torch.Tensor,
    stream_id: int,
    conv_layer_name: LayerNameType,
) -> None:
    del x, weight, positions, addend, residual, out, stream_id, conv_layer_name
    return None


def _register_attention_custom_ops() -> None:
    if not hasattr(torch.ops.vllm, "inkling2_invariant_bf16_linear"):
        direct_register_custom_op(
            op_name="inkling2_invariant_bf16_linear",
            op_func=_inkling2_bf16_linear_impl,
            fake_impl=_inkling2_bf16_linear_fake,
        )
    if not hasattr(torch.ops.vllm, "inkling2_invariant_dynamic_tap_proj"):
        direct_register_custom_op(
            op_name="inkling2_invariant_dynamic_tap_proj",
            op_func=_inkling2_dynamic_tap_proj_impl,
            fake_impl=_inkling2_dynamic_tap_proj_fake,
        )
    if not hasattr(torch.ops.vllm, "inkling2_invariant_tp_all_reduce"):
        direct_register_custom_op(
            op_name="inkling2_invariant_tp_all_reduce",
            op_func=_inkling2_tp_all_reduce_impl,
            fake_impl=_inkling2_tp_all_reduce_fake,
        )
    if not hasattr(torch.ops.vllm, "inkling2_invariant_log_scaling_tau"):
        direct_register_custom_op(
            op_name="inkling2_invariant_log_scaling_tau",
            op_func=_inkling2_log_scaling_tau_impl,
            fake_impl=_inkling2_log_scaling_tau_fake,
        )
    if not hasattr(torch.ops.vllm, "inkling2_invariant_attention"):
        direct_register_custom_op(
            op_name=INKLING2_ATTN_SPLITTING_OP.split("::", 1)[1],
            op_func=_inkling2_invariant_attention_impl,
            mutates_args=["output"],
            fake_impl=_inkling2_invariant_attention_fake,
        )
    if not hasattr(torch.ops.vllm, "inkling2_invariant_sconv"):
        direct_register_custom_op(
            op_name=INKLING2_SCONV_SPLITTING_OP.split("::", 1)[1],
            op_func=_inkling2_invariant_sconv_impl,
            mutates_args=["out"],
            fake_impl=_inkling2_invariant_sconv_fake,
        )


_register_attention_custom_ops()


def inkling2_invariant_bf16_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    if _use_custom_op(hidden_states):
        return torch.ops.vllm.inkling2_invariant_bf16_linear(hidden_states, weight)
    return _inkling2_bf16_linear_impl(hidden_states, weight)


def inkling2_invariant_dynamic_tap_proj(
    x_in: torch.Tensor,
    weight_proj: torch.Tensor,
) -> torch.Tensor:
    if _use_custom_op(x_in):
        return torch.ops.vllm.inkling2_invariant_dynamic_tap_proj(x_in, weight_proj)
    return _inkling2_dynamic_tap_proj_impl(x_in, weight_proj)


def inkling2_invariant_tp_all_reduce(
    hidden_states: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    if int(tp_size) <= 1:
        return hidden_states
    if _use_custom_op(hidden_states):
        return torch.ops.vllm.inkling2_invariant_tp_all_reduce(hidden_states, int(tp_size))
    return _inkling2_tp_all_reduce_impl(hidden_states, int(tp_size))


def inkling2_invariant_log_scaling_tau(
    positions: torch.Tensor,
    n_floor: int = _LOG_SCALING_N_FLOOR,
    alpha: float = _LOG_SCALING_ALPHA,
) -> torch.Tensor:
    if _use_custom_op(positions):
        return torch.ops.vllm.inkling2_invariant_log_scaling_tau(
            positions, int(n_floor), float(alpha)
        )
    return _inkling2_log_scaling_tau_impl(positions, int(n_floor), float(alpha))


# ---------------------------------------------------------------------------
# ShortConv Module (Static & Dynamic k=4)
# ---------------------------------------------------------------------------


class Inkling2InvariantShortConv(nn.Module):
    """0-ULP Inkling-2 causal depthwise ``k=4`` ShortConv (static or dynamic).

    - Static (local K/V, all ``attn_sconv``/``mlp_sconv``): ``weight [C_local, 1, 4]`` BF16.
    - Dynamic (full K/V): ``static_w [4, C_local]`` BF16 + ``weight_proj [HKV_local*4, H]`` BF16.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        owner: Inkling2InvariantConvState,
        stream: int,
        *,
        dynamic_input_size: int | None = None,
        num_heads: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        sharded: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.kernel_size = int(kernel_size)
        self.owner = owner
        self.stream = int(stream)
        self.dynamic = dynamic_input_size is not None
        self.num_heads = int(num_heads)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.sharded = bool(sharded)

        if self.dynamic:
            assert dynamic_input_size is not None
            self.static_w = nn.Parameter(
                torch.empty((self.kernel_size, self.dim), dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.weight_proj = nn.Parameter(
                torch.empty((self.num_heads * self.kernel_size, int(dynamic_input_size)), dtype=torch.bfloat16),
                requires_grad=False,
            )
        else:
            self.weight = nn.Parameter(
                torch.empty((self.dim, 1, self.kernel_size), dtype=torch.bfloat16),
                requires_grad=False,
            )

    @property
    def conv_weight(self) -> torch.Tensor:
        return self.static_w if self.dynamic else self.weight.squeeze(1)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if not self.dynamic and name in ("weight", "conv1d.weight"):
                local = tensor
                if self.sharded and self.tp_size > 1 and int(tensor.shape[0]) != self.dim:
                    local = tensor.narrow(0, self.tp_rank * self.dim, self.dim)
                if not self.weight.is_meta:
                    self.weight.data.copy_(
                        local.to(device=self.weight.device, dtype=torch.bfloat16)
                    )
                loaded.add("weight")
            elif self.dynamic and name in ("static_w", "static_weight"):
                local = tensor
                if self.sharded and self.tp_size > 1 and int(tensor.shape[1]) != self.dim:
                    local = tensor.narrow(1, self.tp_rank * self.dim, self.dim)
                if not self.static_w.is_meta:
                    self.static_w.data.copy_(
                        local.to(device=self.static_w.device, dtype=torch.bfloat16)
                    )
                loaded.add("static_w")
            elif self.dynamic and name in ("weight_proj", "weight_proj.weight"):
                rows = self.num_heads * self.kernel_size
                local = tensor
                if self.sharded and self.tp_size > 1 and int(tensor.shape[0]) != rows:
                    local = tensor.narrow(0, self.tp_rank * rows, rows)
                if not self.weight_proj.is_meta:
                    self.weight_proj.data.copy_(
                        local.to(device=self.weight_proj.device, dtype=torch.bfloat16)
                    )
                loaded.add("weight_proj")
            else:
                raise KeyError(
                    f"Unexpected Inkling-2 ShortConv weight {name!r} (dynamic={self.dynamic})"
                )
        return loaded

    def dynamic_taps(self, x: torch.Tensor) -> torch.Tensor | None:
        if not self.dynamic:
            return None
        return inkling2_invariant_dynamic_tap_proj(x, self.weight_proj)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        addend: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.dynamic:
            raise RuntimeError("Dynamic K/V ShortConv runs inside Inkling2InvariantAttention.")
        target = torch.empty_like(x) if out is None else out
        if _use_custom_op(x):
            torch.ops.vllm.inkling2_invariant_sconv(
                x,
                self.conv_weight,
                positions,
                addend,
                residual,
                target,
                self.stream,
                self.owner.encoded_layer_name,
            )
            return target

        # CPU execution path (testing without CUDA custom-op dispatch).
        conv_md = None
        try:
            attn_md_map = get_forward_context().attn_metadata
            if isinstance(attn_md_map, dict):
                conv_md = attn_md_map.get(self.owner.layer_name)
        except Exception:
            conv_md = None
        self.owner.run_static_sconv(
            self.stream,
            x,
            self.conv_weight,
            positions,
            addend,
            residual,
            target,
            conv_metadata=conv_md,
        )
        return target


# ---------------------------------------------------------------------------
# Inkling-2 0-ULP Attention Layer
# ---------------------------------------------------------------------------

_QKVR_SHARD_MAP: dict[str, int] = {
    # Checkpoint names
    "wq_du.weight": 0,
    "wr_du.weight": 1,
    "gate_attn.weight": 2,
    "attn_sink_proj.weight": 3,
    "wk_dv.weight": 4,
    "wv_dv.weight": 5,
    # HF / VeOmni RL update_weights names
    "q_proj.linear.weight": 0,
    "relative_position_bias.linear.weight": 1,
    "o_proj.gate_proj.weight": 2,
    "sink_proj.weight": 3,
    "k_proj.linear.weight": 4,
    "v_proj.linear.weight": 5,
}


class Inkling2InvariantAttention(nn.Module, AttentionLayerBase):
    """0-ULP Inkling-2 hybrid local-SWA / global-full vLLM attention layer.

    Uses fixed-address BF16 ``qkvr_weight`` (with explicit zero-padding after
    ``sinks`` so ``q_side`` and ``total`` are 8-aligned across TP={1,2,4,8}),
    unsheared ``rel_logits``, learned per-token sinks, sigmoid output gate,
    paged ``Inkling2InvariantConvState`` K/V ShortConv, and RowParallel ``wo_ud``
    with canonical BF16 binary-tree ``SymmP2P`` reduction.
    """

    def __init__(
        self,
        text_config: Any,
        vllm_config: VllmConfig,
        *,
        layer_idx: int,
        is_local: bool,
        conv_state: Inkling2InvariantConvState,
        tp_rank: int = 0,
        tp_size: int = 1,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_local = bool(is_local)
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)

        self.hidden_size = int(_cfg_get(text_config, "hidden_size", 4608))
        full_num_heads = int(
            _cfg_get(text_config, "swa_num_attention_heads")
            if self.is_local and _cfg_get(text_config, "swa_num_attention_heads") is not None
            else _cfg_get(text_config, "num_attention_heads", 48)
        )
        full_num_kv_heads = int(
            _cfg_get(text_config, "swa_num_key_value_heads")
            if self.is_local and _cfg_get(text_config, "swa_num_key_value_heads") is not None
            else _cfg_get(text_config, "num_key_value_heads", 8)
        )
        self.head_dim = int(
            _cfg_get(text_config, "swa_head_dim")
            if self.is_local and _cfg_get(text_config, "swa_head_dim") is not None
            else _cfg_get(text_config, "head_dim", 128)
        )
        self.d_rel = int(_cfg_get(text_config, "d_rel", _D_REL))
        self.sliding_window = int(_cfg_get(text_config, "sliding_window_size", _W_SWA))
        self.rel_extent = (
            self.sliding_window
            if self.is_local
            else int(_cfg_get(text_config, "rel_extent", _REL_EXTENT))
        )
        self.region_size = _R_SWA if self.is_local else _R_GLOBAL
        self.qk_clip = float(_cfg_get(text_config, "qk_l2_clip_threshold", _C_QK))
        self.rel_clip = float(_cfg_get(text_config, "rel_l2_clip_threshold", _C_REL))
        self.clip_eps = float(_cfg_get(text_config, "rms_norm_eps", _CLIP_EPS))
        self.norm_eps = float(_cfg_get(text_config, "rms_norm_eps", _RMS_NORM_EPS))
        self.scaling = float(self.head_dim**-0.5)
        self.sconv_kernel_size = int(
            _cfg_get(
                text_config,
                "sconv_kernel_size",
                _cfg_get(text_config, "conv_kernel_size", _SCONV_KERNEL_SIZE),
            )
        )

        if full_num_heads % self.tp_size != 0 or full_num_kv_heads % self.tp_size != 0:
            raise ValueError(
                f"Heads ({full_num_heads}Q/{full_num_kv_heads}KV) not divisible by tp_size={self.tp_size}"
            )
        self.total_num_heads = full_num_heads
        self.total_num_kv_heads = full_num_kv_heads
        self.num_heads = full_num_heads // self.tp_size
        self.num_kv_heads = full_num_kv_heads // self.tp_size

        q_size = self.num_heads * self.head_dim
        r_size = self.num_heads * self.d_rel
        gate_size = self.num_heads * self.head_dim
        sink_size = self.num_heads
        kv_size = self.num_kv_heads * self.head_dim

        # Explicit zero-padding after sinks so both q_side and total qkvr are 8-aligned.
        raw_q_side = q_size + r_size + gate_size + sink_size
        self._q_pad = (-raw_q_side) % 8
        self._q_side_padded = raw_q_side + self._q_pad
        self._shard_sizes = (q_size, r_size, gate_size, sink_size, kv_size, kv_size)
        self._shard_offsets = (
            0,
            q_size,
            q_size + r_size,
            q_size + r_size + gate_size,
            self._q_side_padded,
            self._q_side_padded + kv_size,
        )
        self._qkvr_total_rows = self._q_side_padded + 2 * kv_size
        self._q_side_splits = (q_size, r_size, gate_size, sink_size, self._q_pad)
        self._all_splits = (q_size, r_size, gate_size, sink_size, self._q_pad, kv_size, kv_size)

        # Fixed-address BF16 weights (never reallocated across load_weights / RL update_weights).
        self.qkvr_weight = nn.Parameter(
            torch.zeros((self._qkvr_total_rows, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.wo_ud = nn.Parameter(
            torch.empty((self.hidden_size, q_size), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.q_scale = nn.Parameter(
            torch.ones((self.num_heads, self.head_dim), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.r_scale = nn.Parameter(
            torch.ones((self.num_heads, self.d_rel), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.rel_logits_proj = nn.Parameter(
            torch.zeros((self.d_rel, self.rel_extent), dtype=torch.bfloat16),
            requires_grad=False,
        )
        # Fixed-address K-major [rel_extent, d_rel] transpose buffer refreshed in place
        # during load_weights() so SM100 CuTe OTF launchers receive a col-major (16, 1024)
        # view whose .transpose(0, 1).contiguous() is a zero-copy, zero-launch CG no-op.
        self.register_buffer(
            "_rel_logits_proj_t",
            torch.zeros((self.rel_extent, self.d_rel), dtype=torch.bfloat16),
            persistent=False,
        )
        from ..fp8_weights import register_discardable_weight_attrs

        register_discardable_weight_attrs(
            self,
            ("_rel_logits_proj_t",),
            depends_on_params=("rel_logits_proj",),
        )

        self.conv_state = conv_state
        self.k_sconv = Inkling2InvariantShortConv(
            kv_size,
            self.sconv_kernel_size,
            conv_state,
            K_STREAM,
            dynamic_input_size=None if self.is_local else self.hidden_size,
            num_heads=self.num_kv_heads,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            sharded=True,
        )
        self.v_sconv = Inkling2InvariantShortConv(
            kv_size,
            self.sconv_kernel_size,
            conv_state,
            V_STREAM,
            dynamic_input_size=None if self.is_local else self.hidden_size,
            num_heads=self.num_kv_heads,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            sharded=True,
        )

        self.kv_cache = torch.tensor([])
        self.impl = _Inkling2InvariantAttentionImpl()
        self._decode_workspace: Any = None

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate Inkling-2 attention layer name: {prefix}")
        static_ctx[prefix] = self

    def clear_workspace(self) -> None:
        self._decode_workspace = None

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        _split_attn_kv_cache(kv_cache, self.num_kv_heads, self.head_dim)
        self.kv_cache = kv_cache

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2InvariantAttentionBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        if SlidingWindowSpec is None or FullAttentionSpec is None:
            raise RuntimeError(
                "vLLM >= 0.35 uses get_kv_cache_config() instead of get_kv_cache_spec()."
            )
        block_size = int(vllm_config.cache_config.block_size)
        if self.is_local:
            return SlidingWindowSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                dtype=torch.bfloat16,
                kv_quant_mode=get_kv_quant_mode("bfloat16"),
                sliding_window=self.sliding_window,
            )
        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            dtype=torch.bfloat16,
            kv_quant_mode=get_kv_quant_mode("bfloat16"),
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> Any:
        """vLLM 0.35 ``KVCacheLayerConfig`` compatibility hook."""
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )

        spec = AttentionSpec(
            block_size=int(vllm_config.cache_config.block_size),
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            dtype=torch.bfloat16,
        )
        if self.is_local:
            return getattr(SlidingWindowManager, "layer_config")(
                spec, sliding_window=self.sliding_window
            )
        return getattr(FullAttentionManager, "layer_config")(spec)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Stream-load checkpoint or HF/VeOmni weights in place into fixed addresses."""
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in _QKVR_SHARD_MAP:
                shard_idx = _QKVR_SHARD_MAP[name]
                local_rows = self._shard_sizes[shard_idx]
                offset = self._shard_offsets[shard_idx]
                local = tensor
                if self.tp_size > 1 and int(tensor.shape[0]) != local_rows:
                    local = tensor.narrow(0, self.tp_rank * local_rows, local_rows)
                if tuple(local.shape) != (local_rows, self.hidden_size):
                    raise ValueError(
                        f"Attention {name} shape mismatch: expected {(local_rows, self.hidden_size)}, "
                        f"got {tuple(local.shape)}"
                    )
                if not self.qkvr_weight.is_meta:
                    self.qkvr_weight.data[offset : offset + local_rows].copy_(
                        local.to(device=self.qkvr_weight.device, dtype=torch.bfloat16)
                    )
                    if self._q_pad > 0:
                        pad_start = self._q_side_padded - self._q_pad
                        self.qkvr_weight.data[pad_start : self._q_side_padded].zero_()
                loaded.add("qkvr_weight")
            elif name in ("wo_ud.weight", "o_proj.linear.weight"):
                local_in = self.num_heads * self.head_dim
                local = tensor
                if self.tp_size > 1 and int(tensor.shape[1]) != local_in:
                    local = tensor.narrow(1, self.tp_rank * local_in, local_in)
                if tuple(local.shape) != (self.hidden_size, local_in):
                    raise ValueError(
                        f"Attention {name} shape mismatch: expected {(self.hidden_size, local_in)}, "
                        f"got {tuple(local.shape)}"
                    )
                if not self.wo_ud.is_meta:
                    self.wo_ud.data.copy_(
                        local.to(device=self.wo_ud.device, dtype=torch.bfloat16)
                    )
                loaded.add("wo_ud")
            elif name in ("q_l2_clip.scale", "q_scale", "q_proj.norm.scale"):
                local = tensor
                if self.tp_size > 1 and int(tensor.shape[0]) != self.num_heads:
                    local = tensor.narrow(0, self.tp_rank * self.num_heads, self.num_heads)
                if not self.q_scale.is_meta:
                    self.q_scale.data.copy_(
                        local.to(device=self.q_scale.device, dtype=torch.bfloat16)
                    )
                loaded.add("q_scale")
            elif name in ("rel_l2_clip.scale", "r_scale", "relative_position_bias.norm.scale"):
                local = tensor
                if self.tp_size > 1 and int(tensor.shape[0]) != self.num_heads:
                    local = tensor.narrow(0, self.tp_rank * self.num_heads, self.num_heads)
                if not self.r_scale.is_meta:
                    self.r_scale.data.copy_(
                        local.to(device=self.r_scale.device, dtype=torch.bfloat16)
                    )
                loaded.add("r_scale")
            elif name in (
                "rel_logits_proj.proj",
                "rel_logits_proj",
                "relative_position_bias.proj",
            ):
                if not self.rel_logits_proj.is_meta:
                    self.rel_logits_proj.data.copy_(
                        tensor.to(device=self.rel_logits_proj.device, dtype=torch.bfloat16)
                    )
                    self.refresh_runtime_buffers()
                loaded.add("rel_logits_proj")
            elif name.startswith(("k_sconv.", "k_proj.sconv.")):
                sub = name.split("sconv.", 1)[1]
                for key in self.k_sconv.load_weights([(sub, tensor)]):
                    loaded.add(f"k_sconv.{key}")
            elif name.startswith(("v_sconv.", "v_proj.sconv.")):
                sub = name.split("sconv.", 1)[1]
                for key in self.v_sconv.load_weights([(sub, tensor)]):
                    loaded.add(f"v_sconv.{key}")
            else:
                raise KeyError(f"Unexpected Inkling-2 attention weight name {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        """Refresh fixed-address transposed ``_rel_logits_proj_t`` in place.

        Called from ``load_weights()`` and ``process_weights_after_loading()`` so
        ``DummyModelLoader``, ``load_state_dict()``, and ``sleep``/``wake_up``
        always keep ``_rel_logits_proj_t`` synchronized with ``rel_logits_proj``
        at its CUDA Graph captured address.
        """
        if not self.rel_logits_proj.is_meta and not self._rel_logits_proj_t.is_meta:
            self._rel_logits_proj_t.copy_(
                self.rel_logits_proj.data.transpose(0, 1).to(
                    device=self._rel_logits_proj_t.device,
                    dtype=self._rel_logits_proj_t.dtype,
                )
            )

    def _project_qkvr(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_k is x_q and x_v is x_q:
            projected = inkling2_invariant_bf16_linear(x_q, self.qkvr_weight)
            q, r, gate, sinks, _pad, k, v = projected.split(self._all_splits, dim=-1)
            return q, r, gate, sinks, k, v

        q_side_w = self.qkvr_weight[: self._q_side_padded]
        k_start = self._shard_offsets[4]
        v_start = self._shard_offsets[5]
        kv_size = self._shard_sizes[4]
        q_proj = inkling2_invariant_bf16_linear(x_q, q_side_w)
        q, r, gate, sinks, _pad = q_proj.split(self._q_side_splits, dim=-1)
        k = inkling2_invariant_bf16_linear(x_k, self.qkvr_weight[k_start : k_start + kv_size])
        v = inkling2_invariant_bf16_linear(x_v, self.qkvr_weight[v_start : v_start + kv_size])
        return q, r, gate, sinks, k, v

    def _use_sm100_otf_rel(
        self,
        q_act: torch.Tensor,
        sinks_act: torch.Tensor,
        gate_act: torch.Tensor,
    ) -> bool:
        """Return True on SM100 BF16 Inkling-2 geometry to run zero-``mRel`` OTF paged attention."""
        if not q_act.is_cuda:
            return False
        from invariant_kernel.kernels.inkling2.attention_cute_sm100 import (
            is_inkling2_cute_sm100_available,
        )

        return bool(
            is_inkling2_cute_sm100_available(q_act.device)
            and q_act.dtype == torch.bfloat16
            and sinks_act.dtype == torch.bfloat16
            and gate_act.dtype == torch.bfloat16
            and self.rel_logits_proj.dtype == torch.bfloat16
            and self.head_dim == 128
            and self.d_rel == _D_REL
            and self.rel_extent == _REL_EXTENT
            and (not self.is_local or self.sliding_window == _W_SWA)
            and self.num_kv_heads > 0
            and (self.num_heads % self.num_kv_heads) == 0
            and (self.num_heads // self.num_kv_heads) <= 8
        )

    def run_attention(
        self,
        q: torch.Tensor,
        r: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        positions: torch.Tensor,
        k_dyn: torch.Tensor | None,
        v_dyn: torch.Tensor | None,
        tau: torch.Tensor | None,
        output: torch.Tensor,
        *,
        attn_metadata: Inkling2InvariantAttentionMetadata | None,
        conv_metadata: Inkling2InvariantSconvMetadata | None,
        slot_mapping: torch.Tensor | None,
    ) -> None:
        """Execute K/V paged ShortConv -> 0-ULP prologue -> paged KV write -> 0-ULP attention."""
        total_tokens = int(q.shape[0])
        if total_tokens == 0:
            return
        if attn_metadata is None or self.kv_cache.numel() == 0:
            output.zero_()
            return

        n_tok = min(total_tokens, int(attn_metadata.num_actual_tokens))
        if n_tok <= 0:
            output.zero_()
            return

        # 1. K/V paged ShortConv over Inkling2InvariantConvState (static on local, dynamic on full).
        if conv_metadata is not None and self.conv_state.kv_cache.numel() > 0:
            k_off, k_w = self.conv_state.stream_ranges[K_STREAM]
            v_off, v_w = self.conv_state.stream_ranges[V_STREAM]
            from invariant_kernel.kernels.inkling2.sconv import (
                inkling2_dynamic_sconv_paged,
                inkling2_static_sconv_paged,
            )

            if self.is_local:
                k_conv = inkling2_static_sconv_paged(
                    k,
                    self.k_sconv.conv_weight,
                    self.conv_state.kv_cache,
                    positions,
                    conv_metadata.block_table,
                    conv_metadata.seq_idx,
                    conv_metadata.slot_mapping,
                    conv_metadata.query_start,
                    k_off,
                    k_w,
                )
                v_conv = inkling2_static_sconv_paged(
                    v,
                    self.v_sconv.conv_weight,
                    self.conv_state.kv_cache,
                    positions,
                    conv_metadata.block_table,
                    conv_metadata.seq_idx,
                    conv_metadata.slot_mapping,
                    conv_metadata.query_start,
                    v_off,
                    v_w,
                )
            else:
                assert k_dyn is not None and v_dyn is not None
                k_conv = inkling2_dynamic_sconv_paged(
                    k,
                    self.k_sconv.static_w,
                    k_dyn,
                    self.conv_state.kv_cache,
                    positions,
                    conv_metadata.block_table,
                    conv_metadata.seq_idx,
                    conv_metadata.slot_mapping,
                    conv_metadata.query_start,
                    k_off,
                    k_w,
                    head_dim=self.head_dim,
                )
                v_conv = inkling2_dynamic_sconv_paged(
                    v,
                    self.v_sconv.static_w,
                    v_dyn,
                    self.conv_state.kv_cache,
                    positions,
                    conv_metadata.block_table,
                    conv_metadata.seq_idx,
                    conv_metadata.slot_mapping,
                    conv_metadata.query_start,
                    v_off,
                    v_w,
                    head_dim=self.head_dim,
                )
        else:
            k_conv = k
            v_conv = v

        # 2. Slice active tokens (padding rows stay zeroed for CUDA Graph safety).
        q_act = q[:n_tok].view(n_tok, self.num_heads, self.head_dim)
        r_act = r[:n_tok].view(n_tok, self.num_heads, self.d_rel)
        k_act = k_conv[:n_tok].view(n_tok, self.num_kv_heads, self.head_dim)
        v_act = v_conv[:n_tok].view(n_tok, self.num_kv_heads, self.head_dim)
        gate_act = gate[:n_tok].view(n_tok, self.num_heads, self.head_dim)
        sinks_act = sinks[:n_tok].view(n_tok, self.num_heads)
        tau_act = None if (self.is_local or tau is None) else tau[:n_tok]
        slots_act = (
            attn_metadata.slot_mapping if slot_mapping is None else slot_mapping
        )[:n_tok]

        # 3. 0-ULP Q/K/V/R prologue (scaled L2 clip Q/R, unscaled L2 clip K, weightless RMSNorm V;
        #    on SM100 emit compact r_eff [n_tok, HQ_local, 16] for on-the-fly mRel fusion,
        #    otherwise materialize unsheared rel_logits [n_tok, HQ_local, rel_extent]).
        from invariant_kernel.kernels.inkling2.prologue import (
            inkling2_attention_prologue,
        )

        use_otf_rel = self._use_sm100_otf_rel(q_act, sinks_act, gate_act)
        q_out, k_out, v_out, rel_or_r_eff, _ = inkling2_attention_prologue(
            q_act,
            k_act,
            v_act,
            r_act,
            self.q_scale,
            self.r_scale,
            self.rel_logits_proj,
            positions[:n_tok],
            is_full_layer=(not self.is_local),
            tau=tau_act,
            qk_threshold=self.qk_clip,
            rel_threshold=self.rel_clip,
            clip_eps=self.clip_eps,
            rms_norm_eps=self.norm_eps,
            materialize_rel_logits=(not use_otf_rel),
        )
        rel_logits_arg: torch.Tensor | None = None if use_otf_rel else rel_or_r_eff
        r_eff_arg: torch.Tensor | None = rel_or_r_eff if use_otf_rel else None
        rel_proj_arg: torch.Tensor | None = (
            self._rel_logits_proj_t.transpose(0, 1) if use_otf_rel else None
        )

        # 4. Write normalized/clipped K/V into BF16 paged KV cache.
        key_cache, value_cache = _split_attn_kv_cache(
            self.kv_cache, self.num_kv_heads, self.head_dim
        )
        from invariant_kernel.kernels.inkling2.attention import (
            inkling2_attention_forward_paged,
            write_kv_cache_paged_inkling2,
        )

        write_kv_cache_paged_inkling2(k_out, v_out, key_cache, value_cache, slots_act)

        # 5. Run 0-ULP paged attention (local SWA R=256 / global full R=512, unsheared OTF/materialized
        #    rel bias, per-token sink + sigmoid gate epilogue). Fail closed on SM100 if CuTe paged cannot run.
        _assert_sm100_cute_paged_eligible(
            q_out,
            key_cache,
            value_cache,
            rel_logits_arg,
            sinks_act,
            gate_act,
            r_eff=r_eff_arg,
            rel_proj=rel_proj_arg,
            layer_name=self.layer_name,
            region_size=self.region_size,
            window_size=self.sliding_window,
            is_local=self.is_local,
        )
        out_3d = output[:n_tok].view(n_tok, self.num_heads, self.head_dim)
        inkling2_attention_forward_paged(
            q_out,
            key_cache,
            value_cache,
            rel_logits_arg,
            sinks_act,
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            gate=gate_act,
            r_eff=r_eff_arg,
            rel_proj=rel_proj_arg,
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=int(attn_metadata.max_query_len),
            is_local=self.is_local,
            window_size=self.sliding_window,
            region_size=self.region_size,
            softmax_scale=self.scaling,
            out=out_3d,
            max_kv_len=int(attn_metadata.max_seq_len),
            workspace=self._decode_workspace,
        )

        if n_tok < total_tokens:
            output[n_tok:].zero_()

    def forward(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        *,
        reduce_results: bool = True,
    ) -> torch.Tensor:
        if x_k is None:
            x_k = x_q
        if x_v is None:
            x_v = x_q
        q, r, gate, sinks, k, v = self._project_qkvr(x_q, x_k, x_v)
        k_dyn = self.k_sconv.dynamic_taps(x_k)
        v_dyn = self.v_sconv.dynamic_taps(x_v)

        attn_gated = torch.empty(gate.shape, dtype=torch.bfloat16, device=q.device)
        if _use_custom_op(q):
            torch.ops.vllm.inkling2_invariant_attention(
                q,
                r,
                k,
                v,
                gate,
                sinks,
                positions,
                k_dyn,
                v_dyn,
                None if self.is_local else tau,
                attn_gated,
                self.encoded_layer_name,
            )
        else:
            attn_md = None
            conv_md = None
            try:
                attn_md_map = get_forward_context().attn_metadata
                if isinstance(attn_md_map, dict):
                    attn_md = attn_md_map.get(self.layer_name)
                    conv_md = attn_md_map.get(self.conv_state.layer_name)
            except Exception:
                pass
            self.run_attention(
                q,
                r,
                k,
                v,
                gate,
                sinks,
                positions,
                k_dyn,
                v_dyn,
                None if self.is_local else tau,
                attn_gated,
                attn_metadata=attn_md,
                conv_metadata=conv_md,
                slot_mapping=None if attn_md is None else attn_md.slot_mapping,
            )

        out = inkling2_invariant_bf16_linear(attn_gated, self.wo_ud)
        if reduce_results and self.tp_size > 1:
            out = inkling2_invariant_tp_all_reduce(out, self.tp_size)
        return out


__all__ = [
    "ATTN_STREAM",
    "Inkling2InvariantAttention",
    "Inkling2InvariantAttentionBackend",
    "Inkling2InvariantAttentionMetadata",
    "Inkling2InvariantConvState",
    "Inkling2InvariantMetadataBuilder",
    "Inkling2InvariantSconvBackend",
    "Inkling2InvariantSconvMetadata",
    "Inkling2InvariantSconvMetadataBuilder",
    "Inkling2InvariantShortConv",
    "K_STREAM",
    "MLP_STREAM",
    "V_STREAM",
    "inkling2_invariant_bf16_linear",
    "inkling2_invariant_dynamic_tap_proj",
    "inkling2_invariant_log_scaling_tau",
    "inkling2_invariant_tp_all_reduce",
]
