# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""FSDP2 FP8 AllGather, GPU FP8 shard cache, and BF16 D2H grad offload for GLM-5.3.

Targets the two dominant communication/offload bottlenecks on 32xB200 GLM-5.3 744B
(where 75 routed MoE expert layers account for ~95.4% of model parameters):

1. **Mode A — Native FSDP2 FP8 AllGather (GPU-resident shards, e.g., 8G/64G)**:
   Installs ``fsdp_pre_all_gather`` / ``fsdp_post_all_gather`` extensions on
   128x128-aligned 3D routed expert weights (``gate_up_proj``, ``down_proj``) and
   optionally 128x128-aligned 2D dense FP8 linear weights (off by default since
   routed experts are ~95.4% of GLM-5.3 and wrapping tiny dense linears inside
   decoder-layer BF16 groups breaks ``use_foreach_copy``). Local shards are
   quantized with the SM100 CuTe 128x128 UE8M0 quantizer (``round_bf16=True``),
   coalesced directly as ``(uint8 qdata, int32 tile_words)`` into FSDP2's single
   flat ``foreach_all_gather`` collective (2.0x less NCCL AllGather traffic and
   ZERO extra NCCL collectives for BOTH ``Shard(0)`` and ``Shard(1)``), and
   wrapped on receipt into :class:`Glm5Fp8Weight` without materializing BF16
   unsharded weights. Because complete 128x128 blocks fit strictly inside every
   local shard, pre-AG quantization is bit-for-bit identical (0-ULP) to BF16
   AllGather followed by post-AG quantization.

2. **Mode B — ``CPUOffloadPolicy``-Compatible GPU FP8 Shard Cache (32xB200 744B)**:
   PyTorch 2.13's ``FSDPParam.all_gather_inputs`` unconditionally transfers the
   full CPU FP32 master shard H2D before invoking ``fsdp_pre_all_gather`` (and
   strips monkey-patched tensor attributes on ``.to(device)``). Installing an
   offload-aware ``all_gather_inputs`` hook caches the quantized local FP8 shard
   (``~21.3 GiB/GPU`` for all 75 GLM-5.3 expert layers on 32 GPUs) in GPU HBM
   and refreshes it strictly once per optimizer step on the next forward unshard
   (after :mod:`fsdp2_cpu_offload_opt`'s per-group ``threading.Event`` confirms
   background CPU AdamW completion), eliminating redundant backward and
   multi-microbatch PCIe H2D transfers and GPU re-quantization.

3. **Async BF16 D2H Gradient Offload, Direct MB1 BF16 Grads & FSDP2 Comm Overlap**:
   PyTorch 2.13's ``foreach_reduce`` upcasts BF16-reduced gradients back to
   ``orig_dtype=float32`` on GPU before issuing D2H copy (2x unnecessary PCIe
   D2H traffic). :func:`install_fsdp2_bf16_grad_d2h_patch` keeps BF16-grad
   offloaded shards in BF16 across PCIe into a bounded pinned BF16 staging pool.
   When paired with :func:`fsdp2_cpu_offload_opt.configure_cpu_offload_adamw`,
   MB1 gradients land directly as CPU BF16 via AVX-512 non-temporal streaming
   copy (zero upcast DDR5 write+read on ``grad_accum=1``!), automatically
   promoting to exact 0-ULP CPU FP32 on MB2 via single-pass AVX-512
   ``bf16_pair_add_to_f32`` and accumulating MB3+ in-place via
   ``f32_add_bf16_inplace``, while leaving FP32-contract parameters (router
   gate, indexer ``weights_proj``) untouched in FP32.
   :func:`configure_glm5_fsdp2_comm_overlap` additionally enables BF16
   ReduceScatter on non-FP32 FSDP2 groups while keeping a single shared NCCL
   communicator by default (``separate_reduce_scatter_group=False``) to avoid
   dual-communicator rank-skew stalls.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from functools import wraps
import gc
import logging
import math
import os
import queue
import sys
import threading
import types
from types import MethodType
from typing import Any
import weakref

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.utils._python_dispatch import return_and_correct_aliasing

from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
    is_deepseek_v41_fp32_param_name,
)
from invariant_kernel.integrations.transformers.glm5.modeling import (
    glm5_is_fp8_linear_name,
    is_glm5_fp32_param_name,
)
from invariant_kernel.integrations.transformers.inkling2.modeling import (
    is_inkling2_fp32_param_name,
)
from invariant_kernel.integrations.veomni.host_memory import (
    pop_best_fit_buffer,
)
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.degradation import record_degradation
from invariant_kernel.kernels.common.fp8.quant import (
    FP8_BLOCK_SIZE,
    dequant_fp8_weight_blocks,
    extract_fp8_weight_for_deepgemm,
    fp8_quantize_weight_128x128,
    unpack_fp8_weight_ue8m0_scales,
)

logger = logging.getLogger(__name__)
_STOP_SENTINEL = object()
_DEFAULT_BF16_D2H_POOL_SLOTS: int = 4
_DEFAULT_BF16_D2H_QUEUE_MAXSIZE: int = 3
_SMALL_BF16_GRAD_MAX_ELEMS: int = 8 * 1024 * 1024  # 16 MiB: isolates dense/gate grads from 604 MiB expert slots
_MAX_DEFAULT_BF16_D2H_THREADS: int = 16
# During active speculative backward CPU AdamW (4 threads/rank = 16/socket), cap
# _AsyncBf16GradOffloader to 3 threads/rank (12/socket) so peak concurrent backward
# OpenMP threads stay strictly <= physical cores/socket (zero libgomp barrier stalls).
_SPEC_BWD_MAX_BF16_D2H_THREADS: int = 3


def _resolve_bf16_grad_d2h_worker_threads(
    base_threads: int | None,
    *,
    explicit_override: bool,
    speculative_bwd_active: bool,
) -> int | None:
    if explicit_override or not speculative_bwd_active:
        return base_threads
    if base_threads is None:
        return _SPEC_BWD_MAX_BF16_D2H_THREADS
    return max(1, min(int(base_threads), _SPEC_BWD_MAX_BF16_D2H_THREADS))
_BF16_CPU_ADD_CHUNK_ELEMS: int = 1024 * 1024  # 4 MiB L2-hot FP32 scratch
_EXPERT_PARAM_NAMES: frozenset[str] = frozenset({"gate_up_proj", "down_proj"})
_DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES: int = 8 * 1024 * 1024 * 1024  # 8 GiB
_OFFLOAD_GPU_L2_MIN_DEVICE_BYTES: int = 140 * 1024 * 1024 * 1024  # 140 GiB (e.g. B200 178 GiB)
_DEFAULT_OFFLOAD_GPU_L2_FP8_CACHE_MAX_BYTES: int = 24 * 1024 * 1024 * 1024  # 24 GiB
# Reserve >=68 GiB HBM headroom on auto-derived B200 L2 slabs so SFT (free_hbm >= 90 GiB
# at step-0 forward -> >=22 GiB >= 21.10 GiB) keeps 100% (150/150) expert shards in L2
# while tight colocated RL caps L2 dynamically with zero CUDACachingAllocator OOM retries.
_OFFLOAD_GPU_L2_MIN_HEADROOM_BYTES: int = 68 * 1024 * 1024 * 1024
_GPU_L2_SLAB_ALIGN_BYTES: int = 256
_MAX_COALESCED_FP32_GROUP_BYTES: int = 1024 * 1024 * 1024  # 1 GiB safety cap for root FP32 coalescing
_DEFAULT_DENSE_UNSHARDED_MAX_BYTES: int = 14 * 1024 * 1024 * 1024  # 14 GiB (48L Inkling-2 = 8.80 GiB, 40L DeepSeek-V4.1 = 12.77 GiB)
_MAX_DENSE_LAYER_BYTES: int = 640 * 1024 * 1024  # 640 MiB per dense decoder layer (DeepSeek-V4.1 L14 w/ Engram = 629.5 MiB)
_INKLING2_MODEL_TYPES: frozenset[str] = frozenset({"inkling2", "inkling2_text"})
_DEEPSEEK_V41_MODEL_TYPES: frozenset[str] = frozenset({"deepseek_v41", "deepseek_v41_text"})
_MAX_INFLIGHT_CPU_CACHE_D2H: int = 4

_PERSISTENT_BF16_GRAD_LOCK = threading.Lock()
_PERSISTENT_BF16_GRAD_PARAMS: list[Callable[[], Any]] = []

_FP8_CACHE_D2H_STREAMS: dict[int, torch.cuda.Stream] = {}
_FP8_CACHE_INFLIGHT_D2H: dict[int, deque[torch.cuda.Event]] = {}

_FSDP_OFFLOAD_AG_PATCHED: bool = False
_FSDP_ORIG_ALL_GATHER_INPUTS_FGET: Callable[[Any], list[torch.Tensor]] | None = None
_FSDP_COPY_OUT_PATCHED: bool = False
_UNPACK_SHIFTS_CACHE: dict[torch.device, torch.Tensor] = {}

_FWD_EXEC_SUBMIT_PATCHED: bool = False
_OPT_INVALIDATION_LOCK = threading.Lock()
_OPT_TO_MODELS: dict[int, tuple[Callable[[], Any], list[Callable[[], Any]]]] = {}

_BF16_GRAD_D2H_ENABLED: bool = False
_BF16_GRAD_D2H_PATCHED: bool = False
_GLOBAL_BF16_D2H_LOCK = threading.Lock()
_GLOBAL_BF16_D2H: _AsyncBf16GradOffloader | None = None
_GLOBAL_BF16_D2H_PID: int | None = None


# ---------------------------------------------------------------------------
# Compact Packed-UE8M0 Tile-Word Scale Helpers (Zero DeepGEMM Re-Transform)
# ---------------------------------------------------------------------------


def extract_packed_tile_words(scale_packed: torch.Tensor) -> torch.Tensor:
    """Extract compact per-128-row ``int32`` UE8M0 tile words from MN-major ``scale_packed``.

    For 3D ``[E, N, K_packed]`` (stride ``(N*K_packed, 1, N)``) returns contiguous
    ``[E, N // 128, K_packed]`` ``int32``. For 2D ``[N, K_packed]`` (stride ``(1, N)``)
    returns contiguous ``[N // 128, K_packed]`` ``int32``.
    """
    if scale_packed.dtype is not torch.int32 or scale_packed.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D or 3D int32 scale_packed, got shape={tuple(scale_packed.shape)} "
            f"dtype={scale_packed.dtype}"
        )
    n = int(scale_packed.shape[-2])
    if n <= 0 or (n % FP8_BLOCK_SIZE) != 0:
        raise ValueError(
            f"extract_packed_tile_words requires N % 128 == 0, got N={n} "
            f"(shape={tuple(scale_packed.shape)})"
        )
    # Always clone into canonical contiguous layout (stride(-1) == 1) so 1-tile
    # shapes like (1, 1) never retain non-unit strides from scale_packed[::128]
    # (which would fail torch's uint8 view in FSDP2 foreach_all_gather) and
    # never pin the 128x larger scale_packed storage alive.
    return scale_packed[..., ::FP8_BLOCK_SIZE, :].clone(memory_format=torch.contiguous_format)


def alloc_packed_scale_buffer(
    n_tiles: int,
    k_packed: int,
    *,
    num_groups: int | None,
    device: torch.device,
) -> torch.Tensor:
    """Allocate DeepGEMM MN-major TMA ``int32`` scale buffer with exact storage size."""
    n = int(n_tiles) * FP8_BLOCK_SIZE
    kp = int(k_packed)
    if num_groups is None:
        return torch.empty_strided((n, kp), (1, n), dtype=torch.int32, device=device)
    e = int(num_groups)
    return torch.empty_strided((e, n, kp), (n * kp, 1, n), dtype=torch.int32, device=device)


def expand_tile_words_to_packed_scale(
    tile_words: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand compact ``[..., N_tiles, K_packed]`` ``int32`` tile words into DeepGEMM MN-major layout.

    Produces the exact ``int32`` bits and MN-major TMA strides
    ``(N * K_packed, 1, N)`` (3D) or ``(1, N)`` (2D) emitted by
    :func:`fp8_quantize_weight_128x128` without invoking ``transform_sf_into_required_layout``.
    When ``out`` is supplied, writes in-place with zero intermediate allocation.
    """
    if tile_words.dtype is not torch.int32 or tile_words.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D or 3D int32 tile_words, got shape={tuple(tile_words.shape)} "
            f"dtype={tile_words.dtype}"
        )
    if tile_words.ndim == 3:
        e, n_tiles, k_packed = map(int, tile_words.shape)
        n = n_tiles * FP8_BLOCK_SIZE
        target = (
            out
            if out is not None
            else alloc_packed_scale_buffer(n_tiles, k_packed, num_groups=e, device=tile_words.device)
        )
        # Underlying contiguous view is [E, K_packed, N] == [E, K_packed, N_tiles, 128].
        target_ekn = target.transpose(1, 2)
        if not target_ekn.is_contiguous():
            raise ValueError(
                f"Expected MN-major 3D scale_packed with contiguous transpose(1,2), "
                f"got shape={tuple(target.shape)} stride={target.stride()}"
            )
        target_ekn.view(e, k_packed, n_tiles, FP8_BLOCK_SIZE).copy_(
            tile_words.permute(0, 2, 1).unsqueeze(-1)
        )
        return target

    n_tiles, k_packed = map(int, tile_words.shape)
    n = n_tiles * FP8_BLOCK_SIZE
    target = (
        out
        if out is not None
        else alloc_packed_scale_buffer(n_tiles, k_packed, num_groups=None, device=tile_words.device)
    )
    target_kn = target.transpose(0, 1)
    if not target_kn.is_contiguous():
        raise ValueError(
            f"Expected MN-major 2D scale_packed with contiguous transpose(0,1), "
            f"got shape={tuple(target.shape)} stride={target.stride()}"
        )
    target_kn.view(k_packed, n_tiles, FP8_BLOCK_SIZE).copy_(
        tile_words.transpose(0, 1).unsqueeze(-1)
    )
    return target


def unpack_tile_words_to_fp32(tile_words: torch.Tensor, *, k: int) -> torch.Tensor:
    """Unpack compact ``[..., N_tiles, K_packed]`` ``int32`` tile words to ``[..., N_tiles, K_tiles]`` FP32."""
    k_tiles = math.ceil(int(k) / FP8_BLOCK_SIZE)
    k_packed = int(tile_words.shape[-1])
    dev = tile_words.device
    shifts = _UNPACK_SHIFTS_CACHE.get(dev)
    if shifts is None or shifts.device != dev:
        shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=dev)
        _UNPACK_SHIFTS_CACHE[dev] = shifts
    exp_bytes = ((tile_words.unsqueeze(-1) >> shifts) & 0xFF).reshape(
        *tile_words.shape[:-1], k_packed * 4
    )[..., :k_tiles]
    return (exp_bytes << 23).to(torch.int32).view(torch.float32).contiguous()


# ---------------------------------------------------------------------------
# Glm5Fp8Weight — BF16-Facing Wrapper Tensor Subclass for FSDP2 FP8 AllGather
# ---------------------------------------------------------------------------


class Glm5Fp8Weight(torch.Tensor):
    """BF16-facing container carrying E4M3 payload + packed UE8M0 & FP32 block scales.

    Exposes:
      - ``.qdata``: contiguous ``float8_e4m3fn`` tensor of shape ``[E, N, K]`` or ``[N, K]``.
      - ``.scale_packed`` (and alias ``.scale_req``): DeepGEMM MN-major TMA ``int32``
        packed UE8M0 scales of shape ``[..., N, ceil(K / 512)]`` ready for zero-overhead
        SM100 DeepGEMM / CuTe GEMMs.
      - ``.scale_fp32`` (and alias ``.scale``): contiguous ``float32`` UE8M0 block scales
        of shape ``[..., N // 128, K // 128]`` (lazily unpacked & cached from compact
        tile words so forward passes incur zero unpack overhead unless requested by
        backward transpose or legacy ``FP8ExpertWeight`` consumers).

    Preserves container identity across PyTorch 2.13 FSDP2 ``detach``, ``alias``,
    ``as_strided``, ``view``, ``new_empty``, ``empty_like``, ``zeros_like``, and
    ``DTensor.to_local()`` without allocating BF16 unsharded parameter storage.
    """

    qdata: torch.Tensor
    scale_packed: torch.Tensor
    _tile_words: torch.Tensor | None
    _scale_fp32_box: list[torch.Tensor | None]

    @staticmethod
    def __new__(
        cls,
        qdata: torch.Tensor,
        scale_packed: torch.Tensor,
        *,
        scale_fp32: torch.Tensor | None = None,
        tile_words: torch.Tensor | None = None,
        _scale_fp32_box: list[torch.Tensor | None] | None = None,
    ) -> Glm5Fp8Weight:
        if qdata.dtype is not torch.float8_e4m3fn:
            raise TypeError(f"Glm5Fp8Weight qdata must be float8_e4m3fn, got {qdata.dtype}")
        if scale_packed.dtype is not torch.int32:
            raise TypeError(
                f"Glm5Fp8Weight scale_packed must be int32 UE8M0, got {scale_packed.dtype}"
            )
        result = torch.Tensor._make_wrapper_subclass(
            cls,
            qdata.shape,
            strides=qdata.stride(),
            device=qdata.device,
            dtype=torch.bfloat16,
        )
        result.qdata = qdata
        result.scale_packed = scale_packed
        result._tile_words = tile_words
        result._scale_fp32_box = _scale_fp32_box if _scale_fp32_box is not None else [scale_fp32]
        return result

    @property
    def scale_req(self) -> torch.Tensor:
        """Alias for ``scale_packed`` (DeepGEMM required TMA layout)."""
        return self.scale_packed

    @property
    def scale_fp32(self) -> torch.Tensor:
        """Return ``[..., N // 128, K // 128]`` FP32 UE8M0 block scales (lazily cached)."""
        cached = self._scale_fp32_box[0]
        if cached is not None:
            return cached
        k = int(self.qdata.shape[-1])
        if self._tile_words is not None:
            unpacked = unpack_tile_words_to_fp32(self._tile_words, k=k)
        else:
            unpacked = unpack_fp8_weight_ue8m0_scales(
                self.scale_packed,
                n=int(self.qdata.shape[-2]),
                k=k,
            )
        self._scale_fp32_box[0] = unpacked
        return unpacked

    @property
    def scale(self) -> torch.Tensor:
        """Standard ``[..., N // 128, K // 128]`` FP32 UE8M0 scales (``FP8ExpertWeight`` compat)."""
        return self.scale_fp32

    def to_local(self) -> Glm5Fp8Weight:
        """Return self for parity with ``DTensor.to_local()`` callers."""
        return self

    def dequantize(self, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Dequantize the FP8 weight blocks to ``dtype`` (fallback BF16 STE / verification)."""
        return dequant_fp8_weight_blocks(self.qdata, self.scale_fp32, dtype=dtype)

    @classmethod
    def __torch_dispatch__(cls, func, types_, args, kwargs=None):
        """Preserve the wrapper across FSDP2 / DTensor views, detaches, and sentinels."""
        kwargs = kwargs or {}
        weight = args[0]
        if not isinstance(weight, Glm5Fp8Weight):
            raise NotImplementedError(
                f"Glm5Fp8Weight does not support {func} with non-Glm5Fp8Weight arg0={type(weight)}"
            )
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            result = cls(
                weight.qdata,
                weight.scale_packed,
                tile_words=weight._tile_words,
                _scale_fp32_box=weight._scale_fp32_box,
            )
            return return_and_correct_aliasing(func, args, kwargs, result)
        if func == torch.ops.aten.as_strided.default:
            size, stride = args[1:3]
            offset = args[3] if len(args) > 3 else kwargs.get("storage_offset", 0)
            if (
                tuple(size) == tuple(weight.shape)
                and tuple(stride) == weight.stride()
                and offset == 0
            ):
                result = cls(
                    weight.qdata,
                    weight.scale_packed,
                    tile_words=weight._tile_words,
                    _scale_fp32_box=weight._scale_fp32_box,
                )
                return return_and_correct_aliasing(func, args, kwargs, result)
        if func == torch.ops.aten.view.default:
            req_shape = tuple(args[1])
            if req_shape == tuple(weight.shape):
                result = cls(
                    weight.qdata,
                    weight.scale_packed,
                    tile_words=weight._tile_words,
                    _scale_fp32_box=weight._scale_fp32_box,
                )
                return return_and_correct_aliasing(func, args, kwargs, result)
        if func == torch.ops.aten.new_empty.default:
            return torch.empty(
                args[1],
                device=kwargs.get("device", weight.device),
                dtype=kwargs.get("dtype", weight.dtype),
            )
        if func == torch.ops.aten.empty_like.default:
            return torch.empty(
                weight.shape,
                device=kwargs.get("device", weight.device),
                dtype=kwargs.get("dtype", weight.dtype),
            )
        if func == torch.ops.aten.zeros_like.default:
            return torch.zeros(
                weight.shape,
                device=kwargs.get("device", weight.device),
                dtype=kwargs.get("dtype", weight.dtype),
            )
        raise NotImplementedError(
            f"Glm5Fp8Weight does not support {func}; consume .qdata / .scale_packed / .scale directly."
        )

    __torch_function__ = torch._C._disabled_torch_function_impl


# ---------------------------------------------------------------------------
# Per-Parameter FSDP2 FP8 AllGather Extension (GPU-Resident + CPUOffloadPolicy)
# ---------------------------------------------------------------------------


def _quantize_local_shard_to_fp8_and_tile_words(
    dev_local: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a contiguous CUDA BF16/FP32 shard to ``(qdata_u8, tile_words_i32)``."""
    q_fp8, s_packed = fp8_quantize_weight_128x128(
        dev_local,
        use_ue8m0=True,
        round_bf16=True,
        transform_for_deepgemm=True,
    )
    tile_words = extract_packed_tile_words(s_packed)
    del s_packed
    return q_fp8.view(torch.uint8), tile_words


def _get_fp8_cache_d2h_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = 0 if device.index is None else int(device.index)
    stream = _FP8_CACHE_D2H_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _FP8_CACHE_D2H_STREAMS[dev_idx] = stream
    return stream


def _throttle_inflight_cpu_cache_d2h(device: torch.device) -> None:
    """Bound concurrent D2H spills so record_stream never accumulates >4 transient GPU shards."""
    dev_idx = 0 if device.index is None else int(device.index)
    q = _FP8_CACHE_INFLIGHT_D2H.get(dev_idx)
    if not q:
        return
    while q and q[0].query():
        q.popleft()
    while len(q) >= _MAX_INFLIGHT_CPU_CACHE_D2H:
        q.popleft().synchronize()


def _record_inflight_cpu_cache_d2h(device: torch.device, ev: torch.cuda.Event) -> None:
    dev_idx = 0 if device.index is None else int(device.index)
    q = _FP8_CACHE_INFLIGHT_D2H.get(dev_idx)
    if q is None:
        q = deque()
        _FP8_CACHE_INFLIGHT_D2H[dev_idx] = q
    q.append(ev)


def _align_up_bytes(n: int, align: int = _GPU_L2_SLAB_ALIGN_BYTES) -> int:
    return (int(n) + align - 1) & ~(align - 1)


def _auto_offload_gpu_l2_budget_bytes(
    device: torch.device | None,
    *,
    total_memory_bytes: int | None = None,
) -> int:
    """Auto-derive Two-Level GPU L2 FP8 cache budget from total device HBM (zero env knobs)."""
    total_mem = total_memory_bytes
    if total_mem is None:
        if device is None or device.type != "cuda" or not torch.cuda.is_available():
            return 0
        try:
            total_mem = int(torch.cuda.get_device_properties(device).total_memory)
        except Exception:
            return 0
    if int(total_mem) >= _OFFLOAD_GPU_L2_MIN_DEVICE_BYTES:
        return int(_DEFAULT_OFFLOAD_GPU_L2_FP8_CACHE_MAX_BYTES)
    record_degradation(
        "fsdp",
        "gpu_l2_disabled_small_hbm",
        (
            f"FSDP2 GPU L2 FP8 shard cache disabled because total HBM "
            f"({int(total_mem) / (1024**3):.1f} GiB) < min threshold "
            f"({_OFFLOAD_GPU_L2_MIN_DEVICE_BYTES / (1024**3):.1f} GiB); streaming from CPU L1."
        ),
        bucket=f"hbm_{int(total_mem) // (1024**3)}g",
        severity="warning",
        total_memory_bytes=int(total_mem),
        min_device_bytes=int(_OFFLOAD_GPU_L2_MIN_DEVICE_BYTES),
    )
    return 0


def _available_hbm_bytes(device: torch.device) -> int:
    """Return available CUDA HBM (driver free + PyTorch caching allocator free)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        free_b, _ = torch.cuda.mem_get_info(device)
        reserved_b = int(torch.cuda.memory_reserved(device))
        allocated_b = int(torch.cuda.memory_allocated(device))
        return int(free_b) + max(0, reserved_b - allocated_b)
    except Exception:
        return 0


def _next_pow2_bytes(nbytes: int) -> int:
    n = int(nbytes)
    if n <= 0:
        return 0
    return 1 << (n - 1).bit_length()


def _partition_pow2_slab_ranges(item_sizes: Sequence[int]) -> list[tuple[int, int]]:
    """Partition ordered item byte sizes into contiguous chunks minimizing pow2 pinned waste."""
    n = len(item_sizes)
    if n == 0:
        return []
    prefix: list[int] = [0] * (n + 1)
    for idx, sz in enumerate(item_sizes):
        prefix[idx + 1] = prefix[idx] + _align_up_bytes(int(sz))

    dp_cost: list[int] = [0] + [1 << 62] * n
    dp_chunks: list[int] = [0] * (n + 1)
    dp_prev: list[int] = [0] * (n + 1)
    for i in range(1, n + 1):
        best_cost = 1 << 62
        best_nchunks = 1 << 30
        best_j = i - 1
        for j in range(i):
            seg_bytes = prefix[i] - prefix[j]
            cand_cost = dp_cost[j] + _next_pow2_bytes(seg_bytes)
            cand_nchunks = dp_chunks[j] + 1
            if cand_cost < best_cost or (
                cand_cost == best_cost and cand_nchunks < best_nchunks
            ):
                best_cost = cand_cost
                best_nchunks = cand_nchunks
                best_j = j
        dp_cost[i] = best_cost
        dp_chunks[i] = best_nchunks
        dp_prev[i] = best_j

    ranges: list[tuple[int, int]] = []
    cur = n
    while cur > 0:
        prev = dp_prev[cur]
        ranges.append((prev, cur))
        cur = prev
    ranges.reverse()
    return ranges


class _CpuL1Slab:
    """Pow2-optimal contiguous pinned CPU slab backing all L1 FP8 local-shard caches.

    Replacing 80 per-parameter ``torch.empty(..., pin_memory=True)`` allocations (each
    rounded up to the next power of 2 in ``CachingHostAllocator``: ``240 GiB/node`` vs
    ``126.6 GiB/node`` raw on 40L DeepSeek-V4.1) with DP-partitioned contiguous pinned
    slabs cuts CPU L1 pinned host RAM to ``128 GiB/node`` (1x 16 GiB slab/rank,
    ``-112 GiB/node`` saved) while preserving single-DMA contiguous ``(q_u8, tile_words)``
    views and exact ``0-ULP`` numerics.
    """

    def __init__(self, *, pin_memory: bool) -> None:
        self._pin_memory: bool = bool(pin_memory)
        self._entries: list[
            tuple[
                _Glm5Fp8AllGatherHook,
                tuple[int, ...],
                int,
                tuple[int, ...],
                int,
                int,
            ]
        ] = []
        self._storages: list[torch.Tensor] = []
        self._total_logical_bytes: int = 0
        self._physical_pow2_bytes: int = 0

    def register_hook(self, hook: _Glm5Fp8AllGatherHook, local_shape: Sequence[int]) -> None:
        q_shape = tuple(int(d) for d in local_shape)
        n_tiles_s = q_shape[-2] // FP8_BLOCK_SIZE
        k_packed_s = (q_shape[-1] + 511) >> 9
        tw_shape = (*q_shape[:-2], n_tiles_s, k_packed_s)
        q_nbytes = int(math.prod(q_shape))
        tw_off_rel = _align_up_bytes(q_nbytes)
        tw_nbytes = int(math.prod(tw_shape)) * 4
        entry_nbytes = tw_off_rel + tw_nbytes
        self._entries.append((hook, q_shape, q_nbytes, tw_shape, tw_nbytes, tw_off_rel))
        self._total_logical_bytes += _align_up_bytes(entry_nbytes)

    @property
    def chunk_count(self) -> int:
        return len(self._storages)

    @property
    def logical_bytes(self) -> int:
        return int(self._total_logical_bytes)

    @property
    def physical_pow2_bytes(self) -> int:
        return int(self._physical_pow2_bytes)

    def materialize(self) -> int:
        if self._storages or not self._entries:
            return self._physical_pow2_bytes
        item_sizes = [tw_off_rel + tw_nbytes for _, _, _, _, tw_nbytes, tw_off_rel in self._entries]
        ranges = _partition_pow2_slab_ranges(item_sizes)
        storages: list[torch.Tensor] = []
        phys_bytes = 0
        for lo, hi in ranges:
            offsets: list[tuple[int, int]] = []
            cursor = 0
            for idx in range(lo, hi):
                _, _, _, _, tw_nbytes, tw_off_rel = self._entries[idx]
                base_off = _align_up_bytes(cursor)
                end_off = base_off + tw_off_rel + tw_nbytes
                offsets.append((base_off, end_off))
                cursor = end_off
            chunk_nbytes = max(1, cursor)
            buf = torch.empty(
                (chunk_nbytes,),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self._pin_memory,
            )
            storages.append(buf)
            phys_bytes += _next_pow2_bytes(chunk_nbytes)
            for idx, (base_off, end_off) in zip(range(lo, hi), offsets):
                hook, q_shape, q_nbytes, tw_shape, tw_nbytes, tw_off_rel = self._entries[idx]
                hook._sync_cpu_cache_events()
                packed_view = buf[base_off:end_off]
                hook._cpu_cached_packed_u8 = packed_view
                hook._cpu_cached_tw_off = tw_off_rel
                hook._cpu_cached_qdata_u8 = packed_view[:q_nbytes].view(q_shape)
                hook._cpu_cached_tile_words = (
                    packed_view[tw_off_rel : tw_off_rel + tw_nbytes]
                    .view(torch.int32)
                    .view(tw_shape)
                )
                hook._cpu_l1_slab = self
        self._storages = storages
        self._physical_pow2_bytes = phys_bytes
        return phys_bytes

    def detach_storage(self) -> None:
        self._storages.clear()
        self._physical_pow2_bytes = 0


def demote_offloaded_expert_master_to_pageable_thp(
    fsdp_param: Any,
    *,
    madvise_fn: Callable[[torch.Tensor], Any] | None = None,
) -> int:
    """Demote an offloaded FP8-hooked expert FP32 master shard from pinned to pageable THP.

    Because FP8-all-gather experts stream 1B FP8 weights from ``_CpuL1Slab`` (never H2D-DMAing
    FP32 master shards) and offload BF16 gradients via ``_AsyncBf16GradOffloader``, keeping
    expert FP32 masters page-locked wastes ``~453.8 GiB/node`` to power-of-2 rounding and locks
    ``960 GiB/node`` of unevictable RAM on 40L DeepSeek-V4.1. Dense parameters keep
    ``pin_memory=True`` untouched so dense H2D/D2H stays asynchronous.
    """
    if not getattr(fsdp_param, "offload_to_cpu", False):
        return 0
    local = getattr(fsdp_param, "_sharded_local_tensor", None)
    if local is None or not isinstance(local, torch.Tensor):
        return 0
    if local.is_meta or local.device.type != "cpu":
        return 0

    # Clear pin_memory first so future reset_sharded_param() / load_state_dict() never re-pins.
    was_pinned_flag = bool(getattr(fsdp_param, "pin_memory", False))
    fsdp_param.pin_memory = False

    sharded_flat = getattr(fsdp_param, "_sharded_param_data", None)
    is_currently_pinned = bool(local.is_pinned()) or bool(
        isinstance(sharded_flat, torch.Tensor) and sharded_flat.is_pinned()
    )
    if not is_currently_pinned and not was_pinned_flag:
        return 0

    padded_size = tuple(int(d) for d in getattr(fsdp_param, "padded_sharded_param_size", local.shape))
    old_nbytes = int(
        sharded_flat.numel() * sharded_flat.element_size()
        if isinstance(sharded_flat, torch.Tensor)
        else local.numel() * local.element_size()
    )
    pageable_padded = torch.empty(
        padded_size,
        dtype=local.dtype,
        device="cpu",
        pin_memory=False,
    )
    if madvise_fn is not None:
        try:
            madvise_fn(pageable_padded)
        except Exception:
            pass
    if tuple(local.shape) == padded_size:
        pageable_padded.copy_(local)
        new_local = pageable_padded
    else:
        shard_dim = int(fsdp_param.fsdp_placement.dim)
        pageable_padded.zero_()
        new_local = pageable_padded.narrow(
            dim=shard_dim, start=0, length=int(local.size(shard_dim))
        )
        new_local.copy_(local)

    fsdp_param._sharded_param_data = pageable_padded.view(-1)
    fsdp_param.sharded_param._local_tensor = new_local
    hook = getattr(fsdp_param, "_glm5_fp8_ag_hook", None)
    if hook is not None and not hasattr(new_local, "fsdp_post_all_gather"):
        _bind_hook_to_local_tensor(new_local, hook)
    return old_nbytes


def ensure_demoted_offloaded_experts_pageable(
    model: torch.nn.Module,
) -> int:
    """Re-verify that FP8-hooked offloaded params with ``pin_memory=False`` stay pageable after resume."""
    re_demoted_bytes = 0
    offload_opt = sys.modules.get(
        "invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt"
    )
    madvise_fn = getattr(offload_opt, "_madvise_hugepage", None) if offload_opt is not None else None
    for submod in _iter_modules(model):
        if not isinstance(submod, FSDPModule):
            continue
        state = submod._get_fsdp_state()
        for group in _iter_fsdp_param_groups(state):
            for fp in group.fsdp_params:
                if getattr(fp, "_glm5_fp8_ag_hook", None) is None:
                    continue
                if not getattr(fp, "offload_to_cpu", False):
                    continue
                if getattr(fp, "pin_memory", True):
                    continue
                local = getattr(fp, "_sharded_local_tensor", None)
                sharded_flat = getattr(fp, "_sharded_param_data", None)
                if (isinstance(local, torch.Tensor) and local.is_pinned()) or (
                    isinstance(sharded_flat, torch.Tensor) and sharded_flat.is_pinned()
                ):
                    re_demoted_bytes += demote_offloaded_expert_master_to_pageable_thp(
                        fp, madvise_fn=madvise_fn
                    )
    return re_demoted_bytes


class _GpuL2Slab:
    """Contiguous single-allocation GPU HBM slab backing Two-Level CPU L1 -> GPU L2 FP8 views.

    Allocating all L2-eligible FP8 shards in one flat ``uint8`` CUDA tensor on the
    first Forward unshard (rather than 150 separate allocations interleaved with
    checkpointed activations) prevents allocator fragmentation and ensures
    ``release_cache(gpu_only=True)`` returns 100% of GPU L2 HBM cleanly for
    colocated RL rollout wake-up.

    When ``min_free_headroom_bytes > 0``, ``materialize()`` dynamically bounds the
    slab to ``min(max_bytes, max(0, avail_hbm - min_free_headroom_bytes))`` using
    live ``torch.cuda.mem_get_info`` + caching-allocator headroom so SFT
    (``avail_hbm >= 90 GiB``) keeps 100% of expert shards in GPU L2 while colocated
    RL gracefully caps (or skips) GPU L2 without triggering OOM defrag retries.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        max_bytes: int | None = None,
        min_free_headroom_bytes: int = 0,
    ) -> None:
        self.device = device
        self._max_bytes: int | None = None if max_bytes is None else max(0, int(max_bytes))
        self._min_free_headroom_bytes: int = max(0, int(min_free_headroom_bytes))
        self._entries: list[
            tuple[
                _Glm5Fp8AllGatherHook,
                tuple[int, ...],
                int,
                tuple[int, ...],
                int,
                int,
                int,
            ]
        ] = []
        self._total_bytes: int = 0
        self._active_bytes: int = 0
        self._storage: torch.Tensor | None = None
        self._materialize_attempted: bool = False

    def register_hook(self, hook: _Glm5Fp8AllGatherHook, local_shape: Sequence[int]) -> None:
        q_shape = tuple(int(d) for d in local_shape)
        n_tiles_s = q_shape[-2] // FP8_BLOCK_SIZE
        k_packed_s = (q_shape[-1] + 511) >> 9
        tw_shape = (*q_shape[:-2], n_tiles_s, k_packed_s)
        q_nbytes = math.prod(q_shape)
        tw_nbytes = math.prod(tw_shape) * 4
        q_off = _align_up_bytes(self._total_bytes)
        tw_off = _align_up_bytes(q_off + q_nbytes)
        self._total_bytes = _align_up_bytes(tw_off + tw_nbytes)
        self._entries.append((hook, q_shape, q_nbytes, tw_shape, tw_nbytes, q_off, tw_off))

    @property
    def is_materialized(self) -> bool:
        return self._storage is not None

    @property
    def active_bytes(self) -> int:
        return int(self._active_bytes) if self._storage is not None else 0

    @property
    def planned_bytes(self) -> int:
        """Planned GPU L2 HBM slab reservation in bytes (non-zero before lazy allocation)."""
        if self._total_bytes <= 0 or not self._entries:
            return 0
        cap = (
            self._total_bytes
            if self._max_bytes is None
            else min(self._total_bytes, self._max_bytes)
        )
        _, planned = self._select_active_prefix(cap)
        return max(int(self.active_bytes), int(planned))

    def _select_active_prefix(self, cap_bytes: int) -> tuple[int, int]:
        """Return ``(num_entries, slab_bytes)`` for the largest prefix fitting in ``cap_bytes``."""
        if cap_bytes <= 0 or not self._entries:
            return 0, 0
        active_n = 0
        active_bytes = 0
        for _hook, _qs, _qn, _tws, tw_nbytes, _q_off, tw_off in self._entries:
            end_bytes = _align_up_bytes(tw_off + tw_nbytes)
            if end_bytes > cap_bytes:
                break
            active_n += 1
            active_bytes = end_bytes
        return active_n, active_bytes

    def materialize(self, device: torch.device | None = None) -> None:
        if self._storage is not None or self._materialize_attempted or self._total_bytes <= 0:
            return
        self._materialize_attempted = True
        target_dev = self.device if device is None else device
        cap_bytes = self._total_bytes
        if self._max_bytes is not None:
            cap_bytes = min(cap_bytes, self._max_bytes)
        if self._min_free_headroom_bytes > 0 and target_dev.type == "cuda":
            avail = _available_hbm_bytes(target_dev)
            hbm_budget = max(0, avail - self._min_free_headroom_bytes)
            cap_bytes = min(cap_bytes, hbm_budget)

        active_n, alloc_bytes = self._select_active_prefix(cap_bytes)
        if active_n <= 0 or alloc_bytes <= 0:
            record_degradation(
                "fsdp",
                "gpu_l2_deferred",
                (
                    f"FSDP2 GPU L2 FP8 slab deferred (0/{len(self._entries)} params; "
                    f"cap={cap_bytes / (1024**3):.2f} GiB, requested={self._total_bytes / (1024**3):.2f} GiB) "
                    f"-> streaming from pinned CPU L1."
                ),
                bucket="materialize",
                severity="warning",
                active_params=0,
                total_params=len(self._entries),
                cap_bytes=int(cap_bytes),
                requested_bytes=int(self._total_bytes),
            )
            self._active_bytes = 0
            return

        buf: torch.Tensor | None = None
        while active_n > 0 and alloc_bytes > 0:
            try:
                buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=target_dev)
                break
            except torch.cuda.OutOfMemoryError:
                active_n, alloc_bytes = self._select_active_prefix(alloc_bytes // 2)
        if buf is None or active_n <= 0:
            record_degradation(
                "fsdp",
                "gpu_l2_deferred",
                (
                    f"FSDP2 GPU L2 FP8 slab allocation OOM-deferred (0/{len(self._entries)} params; "
                    f"requested={self._total_bytes / (1024**3):.2f} GiB) -> streaming from CPU L1."
                ),
                bucket="materialize_oom",
                severity="warning",
                active_params=0,
                total_params=len(self._entries),
                requested_bytes=int(self._total_bytes),
            )
            self._active_bytes = 0
            return

        self._storage = buf
        self._active_bytes = alloc_bytes
        if active_n < len(self._entries):
            record_degradation(
                "fsdp",
                "gpu_l2_partial",
                (
                    f"FSDP2 GPU L2 FP8 slab HBM-capped: {active_n}/{len(self._entries)} params "
                    f"({alloc_bytes / (1024**3):.2f} / {self._total_bytes / (1024**3):.2f} GiB); "
                    f"remainder streams from pinned CPU L1."
                ),
                bucket="materialize_partial",
                severity="warning",
                active_params=int(active_n),
                total_params=len(self._entries),
                active_bytes=int(alloc_bytes),
                requested_bytes=int(self._total_bytes),
            )
        for idx, (hook, q_shape, q_nbytes, tw_shape, tw_nbytes, q_off, tw_off) in enumerate(
            self._entries
        ):
            if idx < active_n:
                hook._cached_packed_u8 = buf[q_off : tw_off + tw_nbytes]
                hook._cached_qdata_u8 = buf[q_off : q_off + q_nbytes].view(q_shape)
                hook._cached_tile_words = (
                    buf[tw_off : tw_off + tw_nbytes].view(torch.int32).view(tw_shape)
                )
            else:
                hook._cached_packed_u8 = None
                hook._cached_qdata_u8 = None
                hook._cached_tile_words = None
            hook._gpu_l2_valid = False
            hook._gpu_l2_local_version = -1
            hook._gpu_l2_local_ptr = -1
            hook._gpu_l2_writeback_seq = -1
            hook._gpu_l2_last_event = None
            hook._gpu_l2_write_stream = None
            hook._gpu_l2_reader_streams.clear()

    def detach_storage(self) -> None:
        self._storage = None
        self._active_bytes = 0
        self._materialize_attempted = False


class _Glm5Fp8AllGatherHook:
    """Per-parameter FSDP2 ``pre``/``post`` AllGather hook with GPU, CPU L1, or Two-Level L1->L2 FP8 cache.

    Works identically for:
      - Mode A (GPU-resident shards): quantizes once per step (cached) or on-the-fly,
        all-gathers 1 B/param ``uint8`` + tiny ``int32`` tile words.
      - Mode B (``CPUOffloadPolicy``):
        * Small shards (total ``<= 8 GiB``): GPU-only FP8 cache.
        * Large shards (total ``> 8 GiB``, e.g. 78L 744B ``21.1 GiB``):
          - **L1 (Pinned CPU FP8 Cache):** pre-allocated & Step-0 AVX-512 pre-filled;
            Step ``t >= 1`` populated directly inside fused AVX-512 CPU AdamW writeback
            (0 GPU quant, 0 D2H spill).
          - **L2 (GPU HBM FP8 Cache, auto-budgeted up to ``24 GiB`` on ``>= 140 GiB`` GPUs):**
            on Forward unshard (L2 miss, L1 hit), H2Ds 1 B/param ``(q_u8, tile_words)``
            from pinned CPU L1 into a single contiguous GPU L2 slab and serves Backward
            recompute + subsequent microbatches directly from GPU L2 (0 Backward H2D,
            100% 0-ULP). ``release_cache(gpu_only=True)`` drops GPU L2 cleanly for RL
            rollout wake-up while keeping pinned CPU L1 valid.
    """

    def __init__(
        self,
        *,
        param_name: str,
        orig_shape: tuple[int, ...],
        shard_dim: int,
        gpu_fp8_cache: bool,
        offload_to_cpu: bool,
        device: torch.device,
        cpu_fp8_cache: bool = False,
        gpu_l2_cache: bool = False,
    ) -> None:
        self.param_name = param_name
        self.shape = tuple(int(d) for d in orig_shape)
        self.shard_dim = int(shard_dim)
        self.gpu_fp8_cache = bool(gpu_fp8_cache)
        self.cpu_fp8_cache = bool(cpu_fp8_cache) and (not self.gpu_fp8_cache)
        self.gpu_l2_cache = bool(gpu_l2_cache) and self.cpu_fp8_cache
        self.offload_to_cpu = bool(offload_to_cpu)
        self.device = device
        n_tiles_full = self.shape[-2] // FP8_BLOCK_SIZE
        k_packed_full = (self.shape[-1] + 511) >> 9
        self._full_tw_shape: tuple[int, ...] = (
            (*self.shape[:-2], n_tiles_full, k_packed_full)
        )

        # GPU FP8 local-shard cache state (direct GPU-only cache OR Two-Level GPU L2 views).
        self._cache_valid: bool = False
        self._cached_packed_u8: torch.Tensor | None = None
        self._cached_qdata_u8: torch.Tensor | None = None
        self._cached_tile_words: torch.Tensor | None = None
        self._cached_local_version: int = -1
        self._cached_local_ptr: int = -1
        self._cached_gpu_write_stream: Any | None = None
        self._cached_gpu_write_event: Any | None = None

        # Two-Level GPU L2 validity & cross-stream ordering state (active only when gpu_l2_cache=True).
        self._gpu_l2_valid: bool = False
        self._gpu_l2_local_version: int = -1
        self._gpu_l2_local_ptr: int = -1
        self._gpu_l2_writeback_seq: int = -1
        self._gpu_l2_slab: _GpuL2Slab | None = None
        self._gpu_l2_last_event: Any | None = None
        self._gpu_l2_write_stream: Any | None = None
        self._gpu_l2_reader_streams: set[Any] = set()

        # Pinned-CPU FP8 local-shard cache state (L1: pre-allocated & reused across steps;
        # populated on Step 0 via parallel AVX-512 bulk quant and on Step t>=1 directly
        # inside fused AVX-512 CPU AdamW writeback with zero GPU->CPU D2H spill).
        self._pin_cpu_cache: bool = bool(device.type == "cuda" and torch.cuda.is_available())
        self._cpu_l1_slab: _CpuL1Slab | None = None
        self._cpu_cached_packed_u8: torch.Tensor | None = None
        self._cpu_cached_tw_off: int = 0
        self._cpu_cached_qdata_u8: torch.Tensor | None = None
        self._cpu_cached_tile_words: torch.Tensor | None = None
        self._cpu_cache_d2h_event: Any | None = None
        self._cpu_cache_read_events: list[Any] = []
        self._cpu_writeback_seq: int = 0
        self._cpu_writeback_pending: bool = False

        # Counters for testing and telemetry.
        self.cache_hits: int = 0
        self.gpu_l2_hits: int = 0
        self.cpu_l1_hits: int = 0
        self.h2d_fp8_transfers: int = 0
        self.cache_misses: int = 0
        self.h2d_bytes_saved: int = 0
        self.quant_ops_saved: int = 0
        self.cpu_quant_fills: int = 0
        self.cpu_d2h_spills: int = 0

    def _sync_cpu_cache_events(self) -> None:
        if self._cpu_cache_d2h_event is not None:
            self._cpu_cache_d2h_event.synchronize()
            self._cpu_cache_d2h_event = None
        if self._cpu_cache_read_events:
            for ev in self._cpu_cache_read_events:
                ev.synchronize()
            self._cpu_cache_read_events.clear()

    def _alloc_cpu_cache_packed(
        self, q_shape: tuple[int, ...], tw_shape: tuple[int, ...]
    ) -> None:
        q_nbytes = int(math.prod(q_shape))
        tw_off = _align_up_bytes(q_nbytes)
        tw_nbytes = int(math.prod(tw_shape)) * 4
        total_nbytes = tw_off + tw_nbytes
        packed = torch.empty(
            (total_nbytes,),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=self._pin_cpu_cache,
        )
        self._cpu_cached_packed_u8 = packed
        self._cpu_cached_tw_off = tw_off
        self._cpu_cached_qdata_u8 = packed[:q_nbytes].view(q_shape)
        self._cpu_cached_tile_words = (
            packed[tw_off : tw_off + tw_nbytes].view(torch.int32).view(tw_shape)
        )

    def preallocate_cpu_cache(self, local_shape: Sequence[int]) -> None:
        """Pre-allocate reusable single-DMA packed pinned CPU buffers for ``(q_u8, tile_words)``."""
        q_shape = tuple(int(d) for d in local_shape)
        n_tiles_s = q_shape[-2] // FP8_BLOCK_SIZE
        k_packed_s = (q_shape[-1] + 511) >> 9
        tw_shape = (*q_shape[:-2], n_tiles_s, k_packed_s)
        if (
            self._cpu_cached_qdata_u8 is not None
            and self._cpu_cached_tile_words is not None
            and tuple(self._cpu_cached_qdata_u8.shape) == q_shape
            and tuple(self._cpu_cached_tile_words.shape) == tw_shape
        ):
            return
        self._sync_cpu_cache_events()
        self._alloc_cpu_cache_packed(q_shape, tw_shape)

    def _ensure_cpu_cache_buffers(
        self, q_u8: torch.Tensor, tw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_shape = tuple(int(d) for d in q_u8.shape)
        tw_shape = tuple(int(d) for d in tw.shape)
        if (
            self._cpu_cached_qdata_u8 is None
            or self._cpu_cached_tile_words is None
            or tuple(self._cpu_cached_qdata_u8.shape) != q_shape
            or tuple(self._cpu_cached_tile_words.shape) != tw_shape
        ):
            self._sync_cpu_cache_events()
            self._alloc_cpu_cache_packed(q_shape, tw_shape)
        assert self._cpu_cached_qdata_u8 is not None and self._cpu_cached_tile_words is not None
        return self._cpu_cached_qdata_u8, self._cpu_cached_tile_words

    def _ensure_gpu_l2_buffers(
        self,
        q_shape: tuple[int, ...],
        tw_shape: tuple[int, ...],
        target_device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            self._cached_qdata_u8 is not None
            and self._cached_tile_words is not None
            and tuple(self._cached_qdata_u8.shape) == q_shape
            and tuple(self._cached_tile_words.shape) == tw_shape
            and self._cached_qdata_u8.device == target_device
        ):
            return self._cached_qdata_u8, self._cached_tile_words
        if self._gpu_l2_slab is not None and target_device.type == "cuda":
            self._gpu_l2_slab.materialize(target_device)
            if (
                self._cached_qdata_u8 is not None
                and self._cached_tile_words is not None
                and tuple(self._cached_qdata_u8.shape) == q_shape
                and tuple(self._cached_tile_words.shape) == tw_shape
                and self._cached_qdata_u8.device == target_device
            ):
                return self._cached_qdata_u8, self._cached_tile_words
            # Slab is HBM-capped and omitted this hook: stay cleanly on pinned CPU L1
            # instead of making fragmented individual GPU allocations.
            return None
        self._cached_qdata_u8 = torch.empty(q_shape, dtype=torch.uint8, device=target_device)
        self._cached_tile_words = torch.empty(tw_shape, dtype=torch.int32, device=target_device)
        return self._cached_qdata_u8, self._cached_tile_words

    def invalidate_gpu_l2(self) -> None:
        """Mark GPU L2 FP8 entry stale without freeing its GPU buffer or invalidating CPU L1."""
        self._gpu_l2_valid = False

    def invalidate_cache(self) -> None:
        """Mark cached FP8 shard (L1 & L2) stale without freeing storage or blocking CPU AdamW."""
        self._cache_valid = False
        self._gpu_l2_valid = False
        self._cached_gpu_write_stream = None
        self._cached_gpu_write_event = None

    def mark_cpu_writeback_pending(self) -> None:
        """Mark an in-flight fused CPU AdamW->FP8 writeback so post-submit hooks never clobber it."""
        self._cache_valid = False
        self._gpu_l2_valid = False
        self._cpu_writeback_pending = True

    def prepare_cpu_fp8_writeback(
        self, local_p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Sync prior GPU DMA readers and return pre-allocated pinned CPU ``(q_u8, tw)`` buffers."""
        if not self.cpu_fp8_cache or local_p.device.type != "cpu" or local_p.ndim not in (2, 3):
            return None
        self._cache_valid = False
        self._gpu_l2_valid = False
        self._sync_cpu_cache_events()
        self.preallocate_cpu_cache(local_p.shape)
        if self._cpu_cached_qdata_u8 is None or self._cpu_cached_tile_words is None:
            return None
        return self._cpu_cached_qdata_u8, self._cpu_cached_tile_words

    def commit_cpu_fp8_writeback(self, local_p: torch.Tensor) -> None:
        """Publish newly CPU-quantized ``(q_u8, tw)`` buffers for next-step Forward/Backward hits."""
        if isinstance(local_p, torch.Tensor) and local_p.is_inference():
            self.abort_cpu_fp8_writeback()
            return
        try:
            ver = int(local_p._version)
        except RuntimeError:
            self.abort_cpu_fp8_writeback()
            return
        if not hasattr(local_p, "fsdp_post_all_gather"):
            _bind_hook_to_local_tensor(local_p, self)
        self._cached_local_version = ver
        self._cached_local_ptr = int(local_p.data_ptr())
        self._cpu_cache_d2h_event = None
        self._cache_valid = True
        self._gpu_l2_valid = False
        self._cpu_writeback_seq += 1
        self._cpu_writeback_pending = False
        self.cpu_quant_fills += 1

    def abort_cpu_fp8_writeback(self) -> None:
        """Fail-closed invalidation when fused CPU writeback is skipped or raises."""
        self._cache_valid = False
        self._gpu_l2_valid = False
        self._cpu_writeback_pending = False

    def fill_cpu_cache_from_local_cpu(
        self,
        local_p: torch.Tensor,
        *,
        num_threads: int | None = None,
    ) -> bool:
        """Populate pinned CPU FP8 cache directly on CPU via bit-exact AVX-512 (zero GPU/D2H spill)."""
        if (
            not self.cpu_fp8_cache
            or local_p.device.type != "cpu"
            or local_p.is_meta
            or local_p.numel() == 0
            or local_p.dtype not in (torch.float32, torch.bfloat16)
            or local_p.ndim not in (2, 3)
        ):
            return False
        try:
            from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
                quantize_fp8_weight_128x128_cpu,
            )
        except Exception:
            return False
        targets = self.prepare_cpu_fp8_writeback(local_p)
        if targets is None:
            return False
        cpu_q, cpu_tw = targets
        res = quantize_fp8_weight_128x128_cpu(
            local_p,
            out_q_u8=cpu_q,
            out_tile_words=cpu_tw,
            num_threads=num_threads,
        )
        if res is None:
            self.abort_cpu_fp8_writeback()
            return False
        self.commit_cpu_fp8_writeback(local_p)
        return True

    def release_cache(self, *, gpu_only: bool = False) -> int:
        """Free GPU (and when ``gpu_only=False``, pinned-CPU L1) FP8 cache buffers; return freed bytes."""
        gpu_freed = self.cached_bytes
        self._cached_packed_u8 = None
        self._cached_qdata_u8 = None
        self._cached_tile_words = None
        self._cached_gpu_write_stream = None
        self._cached_gpu_write_event = None
        self._gpu_l2_valid = False
        self._gpu_l2_local_version = -1
        self._gpu_l2_local_ptr = -1
        self._gpu_l2_writeback_seq = -1
        self._gpu_l2_last_event = None
        self._gpu_l2_write_stream = None
        self._gpu_l2_reader_streams.clear()
        if self._gpu_l2_slab is not None:
            self._gpu_l2_slab.detach_storage()
        if gpu_only:
            if not self.cpu_fp8_cache:
                self._cache_valid = False
                self._cached_local_version = -1
                self._cached_local_ptr = -1
            return gpu_freed
        cpu_freed = self.cpu_cached_bytes
        self._cache_valid = False
        self._cpu_writeback_pending = False
        self._sync_cpu_cache_events()
        self._cpu_cached_packed_u8 = None
        self._cpu_cached_tw_off = 0
        self._cpu_cached_qdata_u8 = None
        self._cpu_cached_tile_words = None
        if self._cpu_l1_slab is not None:
            self._cpu_l1_slab.detach_storage()
        self._cached_local_version = -1
        self._cached_local_ptr = -1
        return gpu_freed + cpu_freed

    @property
    def cached_bytes(self) -> int:
        """Persistent GPU HBM bytes held by this hook's FP8 shard cache."""
        total = 0
        if self._cached_qdata_u8 is not None:
            total += int(self._cached_qdata_u8.numel()) * int(self._cached_qdata_u8.element_size())
        if self._cached_tile_words is not None:
            total += int(self._cached_tile_words.numel()) * int(
                self._cached_tile_words.element_size()
            )
        return total

    @property
    def cpu_cached_bytes(self) -> int:
        """Persistent pinned-CPU host bytes held by this hook's FP8 spill cache."""
        total = 0
        if self._cpu_cached_qdata_u8 is not None:
            total += int(self._cpu_cached_qdata_u8.numel()) * int(
                self._cpu_cached_qdata_u8.element_size()
            )
        if self._cpu_cached_tile_words is not None:
            total += int(self._cpu_cached_tile_words.numel()) * int(
                self._cpu_cached_tile_words.element_size()
            )
        return total

    def _transfer_cpu_l1_to_device(
        self,
        target_device: torch.device,
        *,
        cur_ver: int,
        cur_ptr: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """H2D 1B ``(q_u8, tile_words)`` from pinned CPU L1, promoting into GPU L2 when enabled."""
        assert self._cpu_cached_qdata_u8 is not None and self._cpu_cached_tile_words is not None
        self.h2d_fp8_transfers += 1
        if target_device.type == "cuda":
            cur_stream = torch.cuda.current_stream(target_device)
            if self._cpu_cache_d2h_event is not None:
                cur_stream.wait_event(self._cpu_cache_d2h_event)
            cpu_packed = self._cpu_cached_packed_u8
            packed_ok = (
                cpu_packed is not None
                and cpu_packed.is_contiguous()
                and self._cpu_cached_qdata_u8.data_ptr() == cpu_packed.data_ptr()
                and self._cpu_cached_tile_words.data_ptr()
                == cpu_packed.data_ptr() + self._cpu_cached_tw_off
            )
            if self.gpu_l2_cache:
                l2_bufs = self._ensure_gpu_l2_buffers(
                    tuple(int(d) for d in self._cpu_cached_qdata_u8.shape),
                    tuple(int(d) for d in self._cpu_cached_tile_words.shape),
                    target_device,
                )
                if l2_bufs is not None:
                    if (
                        self._gpu_l2_write_stream is not None
                        and self._gpu_l2_write_stream != cur_stream
                    ):
                        cur_stream.wait_stream(self._gpu_l2_write_stream)
                    for reader_stream in self._gpu_l2_reader_streams:
                        if reader_stream != cur_stream:
                            cur_stream.wait_stream(reader_stream)
                    self._gpu_l2_reader_streams.clear()
                    gpu_q, gpu_tw = l2_bufs
                    gpu_packed = self._cached_packed_u8
                    if (
                        packed_ok
                        and cpu_packed is not None
                        and gpu_packed is not None
                        and gpu_packed.numel() == cpu_packed.numel()
                        and gpu_q.data_ptr() == gpu_packed.data_ptr()
                        and gpu_tw.data_ptr() == gpu_packed.data_ptr() + self._cpu_cached_tw_off
                    ):
                        gpu_packed.copy_(cpu_packed, non_blocking=True)
                        gpu_packed.record_stream(cur_stream)
                    else:
                        gpu_q.copy_(self._cpu_cached_qdata_u8, non_blocking=True)
                        gpu_tw.copy_(self._cpu_cached_tile_words, non_blocking=True)
                        gpu_q.record_stream(cur_stream)
                        gpu_tw.record_stream(cur_stream)
                    read_ev = torch.cuda.Event()
                    read_ev.record(cur_stream)
                    self._cpu_cache_read_events = [
                        ev for ev in self._cpu_cache_read_events if not ev.query()
                    ]
                    self._cpu_cache_read_events.append(read_ev)
                    self._gpu_l2_last_event = read_ev
                    self._gpu_l2_write_stream = cur_stream
                    self._gpu_l2_valid = True
                    self._gpu_l2_local_version = cur_ver
                    self._gpu_l2_local_ptr = cur_ptr
                    self._gpu_l2_writeback_seq = self._cpu_writeback_seq
                    return gpu_q, gpu_tw
            if packed_ok and cpu_packed is not None:
                dev_packed = cpu_packed.to(target_device, non_blocking=True)
                q_nbytes = int(self._cpu_cached_qdata_u8.numel())
                tw_off = self._cpu_cached_tw_off
                tw_nbytes = int(self._cpu_cached_tile_words.numel()) * 4
                q_u8 = dev_packed[:q_nbytes].view(self._cpu_cached_qdata_u8.shape)
                tw = (
                    dev_packed[tw_off : tw_off + tw_nbytes]
                    .view(torch.int32)
                    .view(self._cpu_cached_tile_words.shape)
                )
            else:
                q_u8 = self._cpu_cached_qdata_u8.to(target_device, non_blocking=True)
                tw = self._cpu_cached_tile_words.to(target_device, non_blocking=True)
            read_ev = torch.cuda.Event()
            read_ev.record(cur_stream)
            self._cpu_cache_read_events = [
                ev for ev in self._cpu_cache_read_events if not ev.query()
            ]
            self._cpu_cache_read_events.append(read_ev)
            return q_u8, tw
        return (
            self._cpu_cached_qdata_u8.to(target_device),
            self._cpu_cached_tile_words.to(target_device),
        )

    def _get_or_quantize_local(
        self,
        local: torch.Tensor,
        *,
        target_device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur_ver: int | None = None
        if not (isinstance(local, torch.Tensor) and local.is_inference()):
            try:
                cur_ver = int(local._version)
            except RuntimeError:
                cur_ver = None
        if cur_ver is None:
            self.cache_misses += 1
            dev_local = local.to(target_device, non_blocking=True) if local.device != target_device else local
            q_u8, tw = _quantize_local_shard_to_fp8_and_tile_words(dev_local)
            if dev_local is not local:
                del dev_local
            return q_u8, tw
        cur_ptr = int(local.data_ptr())
        if (
            self.gpu_fp8_cache
            and self._cache_valid
            and self._cached_qdata_u8 is not None
            and self._cached_tile_words is not None
            and self._cached_local_version == cur_ver
            and self._cached_local_ptr == cur_ptr
            and self._cached_qdata_u8.device == target_device
        ):
            if target_device.type == "cuda":
                cur_stream = torch.cuda.current_stream(target_device)
                if (
                    self._cached_gpu_write_stream is not None
                    and cur_stream != self._cached_gpu_write_stream
                ):
                    if self._cached_gpu_write_event is not None:
                        cur_stream.wait_event(self._cached_gpu_write_event)
                    self._cached_qdata_u8.record_stream(cur_stream)
                    self._cached_tile_words.record_stream(cur_stream)
            self.cache_hits += 1
            self.quant_ops_saved += 1
            if local.device.type == "cpu":
                self.h2d_bytes_saved += int(local.numel()) * int(local.element_size())
            return self._cached_qdata_u8, self._cached_tile_words

        if (
            self.gpu_l2_cache
            and self._gpu_l2_valid
            and self._cached_qdata_u8 is not None
            and self._cached_tile_words is not None
            and self._gpu_l2_local_version == cur_ver
            and self._gpu_l2_local_ptr == cur_ptr
            and self._gpu_l2_writeback_seq == self._cpu_writeback_seq
            and self._cached_qdata_u8.device == target_device
        ):
            if target_device.type == "cuda":
                cur_stream = torch.cuda.current_stream(target_device)
                if (
                    self._gpu_l2_write_stream is not None
                    and self._gpu_l2_write_stream != cur_stream
                    and cur_stream not in self._gpu_l2_reader_streams
                ):
                    if self._gpu_l2_last_event is not None:
                        cur_stream.wait_event(self._gpu_l2_last_event)
                    self._cached_qdata_u8.record_stream(cur_stream)
                    self._cached_tile_words.record_stream(cur_stream)
                    self._gpu_l2_reader_streams.add(cur_stream)
            self.cache_hits += 1
            self.gpu_l2_hits += 1
            self.quant_ops_saved += 1
            if local.device.type == "cpu":
                self.h2d_bytes_saved += int(local.numel()) * int(local.element_size())
            return self._cached_qdata_u8, self._cached_tile_words

        if (
            self.cpu_fp8_cache
            and self._cache_valid
            and self._cpu_cached_qdata_u8 is not None
            and self._cpu_cached_tile_words is not None
            and self._cached_local_version == cur_ver
            and self._cached_local_ptr == cur_ptr
        ):
            self.cache_hits += 1
            self.cpu_l1_hits += 1
            self.quant_ops_saved += 1
            q_u8, tw = self._transfer_cpu_l1_to_device(
                target_device,
                cur_ver=cur_ver,
                cur_ptr=cur_ptr,
            )
            if local.device.type == "cpu":
                orig_bytes = int(local.numel()) * int(local.element_size())
                fp8_bytes = (
                    int(q_u8.numel()) * int(q_u8.element_size())
                    + int(tw.numel()) * int(tw.element_size())
                )
                self.h2d_bytes_saved += max(0, orig_bytes - fp8_bytes)
            return q_u8, tw

        self.cache_misses += 1
        if (
            self.cpu_fp8_cache
            and local.device.type == "cpu"
            and local.dtype in (torch.float32, torch.bfloat16)
            and self.fill_cpu_cache_from_local_cpu(local)
        ):
            q_u8, tw = self._transfer_cpu_l1_to_device(
                target_device,
                cur_ver=cur_ver,
                cur_ptr=cur_ptr,
            )
            orig_bytes = int(local.numel()) * int(local.element_size())
            fp8_bytes = (
                int(q_u8.numel()) * int(q_u8.element_size())
                + int(tw.numel()) * int(tw.element_size())
            )
            self.h2d_bytes_saved += max(0, orig_bytes - fp8_bytes)
            return q_u8, tw

        if self.gpu_fp8_cache:
            # Release stale buffers BEFORE quantizing so peak HBM never holds
            # old + new FP8 shards simultaneously and refresh is a zero-copy swap.
            self._cached_packed_u8 = None
            self._cached_qdata_u8 = None
            self._cached_tile_words = None
            self._cached_gpu_write_stream = None
            self._cached_gpu_write_event = None
        if local.device != target_device:
            dev_local = local.to(target_device, non_blocking=True)
        else:
            dev_local = local
        q_u8, tw = _quantize_local_shard_to_fp8_and_tile_words(dev_local)
        if dev_local is not local:
            del dev_local

        if self.gpu_fp8_cache:
            self._cached_qdata_u8 = q_u8
            self._cached_tile_words = tw
            self._cache_valid = True
            self._cached_local_version = cur_ver
            self._cached_local_ptr = cur_ptr
            if target_device.type == "cuda":
                cur_stream = torch.cuda.current_stream(target_device)
                write_ev = torch.cuda.Event()
                write_ev.record(cur_stream)
                self._cached_gpu_write_stream = cur_stream
                self._cached_gpu_write_event = write_ev
            else:
                self._cached_gpu_write_stream = None
                self._cached_gpu_write_event = None
            return self._cached_qdata_u8, self._cached_tile_words

        if self.cpu_fp8_cache:
            self.cpu_d2h_spills += 1
            cpu_q, cpu_tw = self._ensure_cpu_cache_buffers(q_u8, tw)
            if target_device.type == "cuda":
                cur_stream = torch.cuda.current_stream(target_device)
                d2h_stream = _get_fp8_cache_d2h_stream(target_device)
                _throttle_inflight_cpu_cache_d2h(target_device)
                d2h_stream.wait_stream(cur_stream)
                if self._cpu_cache_read_events:
                    for ev in self._cpu_cache_read_events:
                        d2h_stream.wait_event(ev)
                    self._cpu_cache_read_events.clear()
                d2h_ok = False
                try:
                    with torch.cuda.stream(d2h_stream):
                        cpu_q.copy_(q_u8, non_blocking=True)
                        cpu_tw.copy_(tw, non_blocking=True)
                        d2h_ev = torch.cuda.Event()
                        d2h_ev.record(d2h_stream)
                    q_u8.record_stream(d2h_stream)
                    tw.record_stream(d2h_stream)
                    self._cpu_cache_d2h_event = d2h_ev
                    _record_inflight_cpu_cache_d2h(target_device, d2h_ev)
                    d2h_ok = True
                finally:
                    if not d2h_ok:
                        d2h_stream.synchronize()
            else:
                cpu_q.copy_(q_u8)
                cpu_tw.copy_(tw)
            self._cache_valid = True
            self._cached_local_version = cur_ver
            self._cached_local_ptr = cur_ptr
            if self.gpu_l2_cache and target_device.type == "cuda":
                l2_bufs = self._ensure_gpu_l2_buffers(
                    tuple(int(d) for d in q_u8.shape),
                    tuple(int(d) for d in tw.shape),
                    target_device,
                )
                if l2_bufs is not None:
                    cur_stream = torch.cuda.current_stream(target_device)
                    if (
                        self._gpu_l2_write_stream is not None
                        and self._gpu_l2_write_stream != cur_stream
                    ):
                        cur_stream.wait_stream(self._gpu_l2_write_stream)
                    for reader_stream in self._gpu_l2_reader_streams:
                        if reader_stream != cur_stream:
                            cur_stream.wait_stream(reader_stream)
                    self._gpu_l2_reader_streams.clear()
                    gpu_q, gpu_tw = l2_bufs
                    gpu_q.copy_(q_u8, non_blocking=True)
                    gpu_tw.copy_(tw, non_blocking=True)
                    gpu_q.record_stream(cur_stream)
                    gpu_tw.record_stream(cur_stream)
                    l2_ev = torch.cuda.Event()
                    l2_ev.record(cur_stream)
                    self._gpu_l2_last_event = l2_ev
                    self._gpu_l2_write_stream = cur_stream
                    self._gpu_l2_valid = True
                    self._gpu_l2_local_version = cur_ver
                    self._gpu_l2_local_ptr = cur_ptr
                    self._gpu_l2_writeback_seq = self._cpu_writeback_seq
                    return gpu_q, gpu_tw
            return q_u8, tw

        return q_u8, tw

    def pre_from_local(
        self,
        local: torch.Tensor,
        mesh: Any,
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
        module: torch.nn.Module,
        mp_policy: Any,
        *,
        target_device: torch.device | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[Any, ...]]:
        del outer_size, outer_stride, module, mp_policy
        dev = self.device if target_device is None else target_device
        q_u8, tw = self._get_or_quantize_local(local, target_device=dev)
        world_size = int(mesh.size())
        if world_size <= 1:
            # PyTorch 2.13 wait_for_unshard(world_size==1) copies only all_gather_inputs[0].
            return (q_u8,), (None, tw, None)
        # Coalesce compact int32 tile_words directly into FSDP2's single flat
        # foreach_all_gather collective (zero extra NCCL AllGather calls, zero
        # cross-stream communicator contention, and zero work.wait() stalls!).
        return (q_u8, tw), ()

    def pre(
        self,
        local: torch.Tensor,
        mesh: Any,
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
        module: torch.nn.Module,
        mp_policy: Any,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[Any, ...]]:
        return self.pre_from_local(
            local,
            mesh,
            outer_size,
            outer_stride,
            module,
            mp_policy,
            target_device=self.device if local.device.type == "cpu" else local.device,
        )

    def post(
        self,
        local: torch.Tensor,
        outputs: tuple[torch.Tensor, ...],
        metadata: tuple[Any, ...],
        param_dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
    ) -> tuple[Glm5Fp8Weight, tuple[torch.Tensor, ...]] | None:
        del local, param_dtype
        qdata = outputs[0].view(torch.float8_e4m3fn).view(self.shape)
        coalesced_tw = len(outputs) >= 2
        if coalesced_tw:
            full_tw = outputs[1].view(self._full_tw_shape)
        else:
            gathered, local_tw, work = metadata
            if work is not None:
                work.wait()
            if gathered is not None and gathered.is_cuda:
                stream = torch.cuda.current_stream(gathered.device)
                gathered.record_stream(stream)
                local_tw.record_stream(stream)

            if gathered is None:
                full_tw = local_tw.clone() if out is None else local_tw
            elif self.shard_dim == 0:
                world_size = int(gathered.shape[0])
                full_tw = gathered.reshape(
                    world_size * int(local_tw.shape[0]), *local_tw.shape[1:]
                )
            else:
                full_tw = torch.cat(gathered.unbind(0), dim=self.shard_dim)

        if out is not None:
            target = out._local_tensor if isinstance(out, DTensor) else out
            if not isinstance(target, Glm5Fp8Weight):
                raise TypeError(
                    f"Expected Glm5Fp8Weight target in post_all_gather, got {type(target)}"
                )
            # Match PyTorch FSDP2 foreach_all_gather_copy_out: preserve inner tensor version
            # counters so autograd functions saving qdata/scale_packed under reshard_after_forward
            # + grad_ckpt=False never fail with an in-place version mismatch on backward unshard.
            preserve = tuple(
                t
                for t in (target.qdata, target.scale_packed, target._tile_words)
                if t is not None and not t.is_inference()
            )
            with torch.autograd._unsafe_preserve_version_counter(preserve):
                # Avoid redundant full-tensor self-copy when target.qdata already views outputs[0].
                if target.qdata.data_ptr() != qdata.data_ptr():
                    target.qdata.view(torch.uint8).copy_(qdata.view(torch.uint8))
                if target._tile_words is not None and target._tile_words.shape == full_tw.shape:
                    if target._tile_words.data_ptr() != full_tw.data_ptr():
                        target._tile_words.copy_(full_tw)
                else:
                    target._tile_words = full_tw if coalesced_tw else full_tw.contiguous()
                expand_tile_words_to_packed_scale(target._tile_words, out=target.scale_packed)
            target._scale_fp32_box[0] = None
            return None

        if coalesced_tw:
            # outputs[1] is already owned by FSDPParam.all_gather_outputs[1] and managed
            # by FSDP2's alloc_all_gather_outputs/free_unsharded_param lifecycle (zero copy).
            scale_packed = expand_tile_words_to_packed_scale(full_tw)
            weight = Glm5Fp8Weight(qdata, scale_packed, tile_words=full_tw)
            return weight, (scale_packed,)

        full_tw_owned = (
            full_tw if (gathered is None or full_tw.is_contiguous()) else full_tw.contiguous()
        )
        if full_tw_owned is local_tw or (
            gathered is not None and full_tw_owned.data_ptr() == gathered.data_ptr()
        ):
            # Own an independent storage managed by FSDP2's free_storage/alloc_storage lifecycle.
            full_tw_owned = full_tw_owned.clone()
        scale_packed = expand_tile_words_to_packed_scale(full_tw_owned)
        weight = Glm5Fp8Weight(qdata, scale_packed, tile_words=full_tw_owned)
        return weight, (scale_packed, full_tw_owned)


def _bind_hook_to_local_tensor(local: torch.Tensor, hook: _Glm5Fp8AllGatherHook) -> None:
    local.fsdp_pre_all_gather = MethodType(hook.pre, local)
    local.fsdp_post_all_gather = MethodType(hook.post, local)


def _install_fsdp_offload_fp8_all_gather_patch() -> bool:
    """Idempotently patch ``FSDPParam.all_gather_inputs`` so ``CPUOffloadPolicy`` supports FP8 cache.

    Stock PyTorch 2.13 ``FSDPParam.all_gather_inputs`` runs
    ``sharded_local_tensor = sharded_local_tensor.to(self.device, non_blocking=True)``
    BEFORE calling ``fsdp_pre_all_gather``, which (a) strips monkey-patched
    methods off the returned CUDA tensor and (b) forces a redundant CPU->GPU
    FP32 transfer on every backward/microbatch unshard even when the GPU FP8
    shard cache is warm. Non-FP8 parameters pass straight through to the stock
    property untouched.
    """
    global _FSDP_OFFLOAD_AG_PATCHED, _FSDP_ORIG_ALL_GATHER_INPUTS_FGET
    if _FSDP_OFFLOAD_AG_PATCHED:
        return True

    from torch.distributed.fsdp._fully_shard import _fsdp_param as fsdp_param_mod

    fsdp_param_cls = fsdp_param_mod.FSDPParam
    sharded_state_enum = fsdp_param_mod.ShardedState
    orig_prop = fsdp_param_cls.all_gather_inputs
    orig_fget = orig_prop.fget
    if orig_fget is None:
        return False
    if getattr(orig_fget, "_fp8_ag_patched", False):
        _FSDP_OFFLOAD_AG_PATCHED = True
        return True

    _FSDP_ORIG_ALL_GATHER_INPUTS_FGET = orig_fget

    def _patched_all_gather_inputs(self) -> list[torch.Tensor]:
        hook: _Glm5Fp8AllGatherHook | None = getattr(self, "_glm5_fp8_ag_hook", None)
        if hook is None:
            return orig_fget(self)

        self._assert_in_states(
            sharded_state_enum.SHARDED,
            sharded_state_enum.SHARDED_POST_FORWARD,
        )
        if self.sharded_state != sharded_state_enum.SHARDED:
            raise NotImplementedError(
                "Glm5 FP8 all-gather does not support SHARDED_POST_FORWARD partial resharding."
            )
        local = self._sharded_local_tensor
        # Re-bind if reset_sharded_param / load_state_dict replaced the local tensor object.
        if not hasattr(local, "fsdp_post_all_gather"):
            _bind_hook_to_local_tensor(local, hook)
            if not hasattr(self, "_extensions_data"):
                self._init_extensions()
            hook.invalidate_cache()

        all_gather_inputs, self._extensions_data.all_gather_metadata = hook.pre_from_local(
            local,
            self.shard_mesh_from_root,
            self._orig_size,
            self._contiguous_orig_stride,
            self._module_info.module,
            self.mp_policy,
            target_device=self.device,
        )
        if local.size() != self.padded_sharded_param_size and any(
            t.size() != self.padded_sharded_param_size for t in all_gather_inputs
        ):
            raise AssertionError(
                "Unevenly sharded FP8 parameter requires padded all-gather inputs: "
                f"expected {self.padded_sharded_param_size}, got {[t.size() for t in all_gather_inputs]}"
            )
        self._extensions_data.all_gather_input_sizes = [t.size() for t in all_gather_inputs]
        return [t.view(-1) for t in all_gather_inputs]

    _patched_all_gather_inputs._fp8_ag_patched = True  # type: ignore[attr-defined]
    _patched_all_gather_inputs._original_all_gather_inputs = orig_fget  # type: ignore[attr-defined]
    fsdp_param_cls.all_gather_inputs = property(_patched_all_gather_inputs)
    _FSDP_OFFLOAD_AG_PATCHED = True
    try:
        from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
            install_fsdp2_coalesced_offload_ag_patch,
        )

        install_fsdp2_coalesced_offload_ag_patch()
    except Exception:
        pass
    try:
        _install_fsdp_multi_input_shard_copy_out_patch()
    except Exception:
        pass
    return True


def _direct_ag_copy_out_tensor(
    ag_out_u8: torch.Tensor,
    byte_off: int,
    row_bytes: int,
    target_tensor: torch.Tensor,
    elem_size: Sequence[int],
    shard_dim: int,
    world_size: int,
) -> None:
    """Zero-temp 16B-vectorized direct copy from ``all_gather_output`` to ``Shard(d)`` target.

    Replaces ``split_with_sizes_copy`` into a temporary ``[ws, ...]`` buffer +
    unvectorized ``torch.cat(chunks, dim=shard_dim, out=target)`` (``CatArrayBatchedCopy``),
    eliminating 1.53 GiB temp HBM per layer and doubling effective B200 HBM3e bandwidth
    (``3.1 TB/s -> 6.5 TB/s``) at exact 0-ULP bitwise parity.
    """
    dst_u8 = target_tensor.view(-1).view(torch.uint8)
    total_bytes = int(dst_u8.numel())
    if total_bytes == 0:
        return
    shard_bytes = total_bytes // world_size
    outer_dim = 1
    for d in elem_size[:shard_dim]:
        outer_dim *= int(d)
    inner_bytes = shard_bytes // outer_dim

    ag_ptr = int(ag_out_u8.data_ptr())
    dst_ptr = int(dst_u8.data_ptr())
    for vec_dtype, vec_bytes in (
        (torch.complex128, 16),
        (torch.int64, 8),
        (torch.int32, 4),
        (torch.uint8, 1),
    ):
        if (
            (byte_off % vec_bytes) == 0
            and (row_bytes % vec_bytes) == 0
            and (inner_bytes % vec_bytes) == 0
            and (ag_ptr % vec_bytes) == 0
            and (dst_ptr % vec_bytes) == 0
        ):
            iv = inner_bytes // vec_bytes
            base_v = ag_out_u8.view(vec_dtype)
            src_v = torch.as_strided(
                base_v,
                size=(world_size, outer_dim, iv),
                stride=(row_bytes // vec_bytes, iv, 1),
                storage_offset=base_v.storage_offset() + (byte_off // vec_bytes),
            )
            dst_v = dst_u8.view(vec_dtype).view(outer_dim, world_size, iv)
            dst_v.copy_(src_v.transpose(0, 1))
            return


def _try_direct_rs_copy_in_shard_dim(
    fsdp_params: Sequence[Any],
    unsharded_grads: Sequence[torch.Tensor],
    reduce_scatter_input: torch.Tensor,
    world_size: int,
) -> bool:
    """Zero-temp 16B-vectorized direct ``Shard(d!=0)`` copy-in for ``foreach_reduce``.

    Replaces ``torch.cat(torch.chunk(grad, ws, dim=shard_dim), dim=0)`` (which
    allocates a 3.06 GiB temp buffer and hits ~860 GB/s ``CatArrayBatchedCopy``)
    + ``foreach_reduce_scatter_copy_in`` double-copy with one direct 16-byte
    vectorized transpose-copy into ``reduce_scatter_input`` (~6.8 TB/s on B200,
    7.8x faster, 0 temp HBM, 0-ULP bit-identical).
    """
    if world_size <= 1 or not reduce_scatter_input.is_contiguous():
        return False
    if not any(fp.fsdp_placement.dim != 0 for fp in fsdp_params):
        return False
    rs_dtype = reduce_scatter_input.dtype
    itemsize = int(reduce_scatter_input.element_size())
    total_numel = 0
    for fp, grad in zip(fsdp_params, unsharded_grads):
        if grad.dtype != rs_dtype or not grad.is_contiguous():
            return False
        sdim = int(fp.fsdp_placement.dim)
        if grad.size(sdim) % world_size != 0:
            return False
        total_numel += int(grad.numel())
    if total_numel != int(reduce_scatter_input.numel()):
        return False

    row_bytes = (total_numel // world_size) * itemsize
    rs_u8 = reduce_scatter_input.view(-1).view(torch.uint8)
    rs_ptr = int(rs_u8.data_ptr())
    byte_off = 0
    for fp, grad in zip(fsdp_params, unsharded_grads):
        shard_bytes = (int(grad.numel()) // world_size) * itemsize
        if shard_bytes == 0:
            continue
        sdim = int(fp.fsdp_placement.dim)
        outer_dim = 1
        for d in grad.shape[:sdim]:
            outer_dim *= int(d)
        inner_bytes = shard_bytes // outer_dim
        src_u8 = grad.view(-1).view(torch.uint8)
        src_ptr = int(src_u8.data_ptr())
        for vec_dtype, vec_bytes in (
            (torch.complex128, 16),
            (torch.int64, 8),
            (torch.int32, 4),
            (torch.uint8, 1),
        ):
            if (
                (byte_off % vec_bytes) == 0
                and (row_bytes % vec_bytes) == 0
                and (inner_bytes % vec_bytes) == 0
                and (src_ptr % vec_bytes) == 0
                and (rs_ptr % vec_bytes) == 0
            ):
                iv = inner_bytes // vec_bytes
                src_v = src_u8.view(vec_dtype).view(outer_dim, world_size, iv)
                base_v = rs_u8.view(vec_dtype)
                dst_v = torch.as_strided(
                    base_v,
                    size=(world_size, outer_dim, iv),
                    stride=(row_bytes // vec_bytes, iv, 1),
                    storage_offset=base_v.storage_offset() + (byte_off // vec_bytes),
                )
                dst_v.copy_(src_v.transpose(0, 1))
                break
        byte_off += shard_bytes
    return True


def _install_fsdp_multi_input_shard_copy_out_patch() -> bool:
    """Idempotently patch ``foreach_all_gather_copy_out`` for zero-temp vectorized ``Shard(d!=0)``.

    Handles BOTH multi-input FP8 ``(q_u8, tile_words)`` and single-input BF16
    ``Shard(d!=0)`` parameters without allocating temporary full-size buffers or
    launching unvectorized ``torch.cat`` (``CatArrayBatchedCopy``).
    """
    global _FSDP_COPY_OUT_PATCHED
    if _FSDP_COPY_OUT_PATCHED:
        return True

    from torch.distributed.fsdp._fully_shard import (
        _fsdp_collectives as fsdp_collectives,
        _fsdp_param as fsdp_param_mod,
        _fsdp_param_group as fsdp_param_group,
    )

    orig_copy_out = fsdp_collectives.foreach_all_gather_copy_out
    if getattr(orig_copy_out, "_glm5_fp8_multi_shard_patched", False):
        if fsdp_param_group.foreach_all_gather_copy_out is not orig_copy_out:
            fsdp_param_group.foreach_all_gather_copy_out = orig_copy_out
        _FSDP_COPY_OUT_PATCHED = True
        return True

    sharded_state_enum = fsdp_param_mod.ShardedState

    @torch.no_grad()
    @wraps(orig_copy_out)
    def _patched_foreach_all_gather_copy_out(all_gather_result, fsdp_params, group):
        has_shard_i = any(fp.fsdp_placement.dim != 0 for fp in fsdp_params)
        if not has_shard_i:
            return orig_copy_out(all_gather_result, fsdp_params, group)

        (
            all_gather_output,
            all_gather_event,
            all_gather_work,
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            all_gather_input_split_sizes,
        ) = all_gather_result
        _dtype, device = all_gather_output.dtype, all_gather_output.device
        device_handle = fsdp_collectives._get_device_handle(device.type)
        if all_gather_event is not None:
            device_handle.current_stream().wait_event(all_gather_event)
        if isinstance(all_gather_work, dist.distributed_c10d.Work):
            all_gather_work.wait()
        world_size = group.size()

        all_targets: list[torch.Tensor] = []
        copy_plan: list[tuple[torch.Tensor, Sequence[int], int, int]] = []
        for all_gather_input_numels, all_gather_input_dtypes, fsdp_param in zip(
            param_all_gather_input_numels, param_all_gather_input_dtypes, fsdp_params
        ):
            fsdp_param.init_all_gather_outputs(
                all_gather_input_numels,
                all_gather_input_dtypes,
                world_size,
                device,
            )
            fsdp_param.alloc_all_gather_outputs()
            shard_dim = int(fsdp_param.fsdp_placement.dim)
            default_sharded_size = (
                fsdp_param.padded_sharded_param_size
                if fsdp_param.sharded_state == sharded_state_enum.SHARDED
                else fsdp_param._sharded_post_forward_param_data.size()
            )
            ext_sizes = (
                fsdp_param._extensions_data.all_gather_input_sizes
                if getattr(fsdp_param, "_glm5_fp8_ag_hook", None) is not None
                and hasattr(fsdp_param, "_extensions_data")
                else ()
            )
            for idx, (target_out, inp_numel) in enumerate(
                zip(fsdp_param.all_gather_outputs, all_gather_input_numels)
            ):
                elem_size = ext_sizes[idx] if idx < len(ext_sizes) else default_sharded_size
                shard_bytes = int(inp_numel) * int(target_out.element_size())
                copy_plan.append((target_out, elem_size, shard_dim, shard_bytes))
                all_targets.append(target_out)

        ag_out_u8 = all_gather_output.view(world_size, -1).view(torch.uint8)
        row_bytes = int(ag_out_u8.size(1))
        non_inf_targets = tuple(t for t in all_targets if not t.is_inference())

        def _do_direct_copies() -> None:
            byte_off = 0
            for target_out, elem_size, shard_dim, shard_bytes in copy_plan:
                if shard_bytes > 0:
                    _direct_ag_copy_out_tensor(
                        ag_out_u8,
                        byte_off,
                        row_bytes,
                        target_out,
                        elem_size,
                        shard_dim,
                        world_size,
                    )
                    byte_off += shard_bytes

        if non_inf_targets:
            with torch.autograd._unsafe_preserve_version_counter(non_inf_targets):
                _do_direct_copies()
        else:
            _do_direct_copies()

    _patched_foreach_all_gather_copy_out._glm5_fp8_multi_shard_patched = True  # type: ignore[attr-defined]
    _patched_foreach_all_gather_copy_out._original_foreach_all_gather_copy_out = orig_copy_out  # type: ignore[attr-defined]
    fsdp_collectives.foreach_all_gather_copy_out = _patched_foreach_all_gather_copy_out
    fsdp_param_group.foreach_all_gather_copy_out = _patched_foreach_all_gather_copy_out
    _FSDP_COPY_OUT_PATCHED = True
    return True


# ---------------------------------------------------------------------------
# Model Parameter Selection & Public Registration / Invalidation API
# ---------------------------------------------------------------------------


def _is_fp32_contract_param_name(name: str) -> bool:
    """Return True for FP32-contract parameters across GLM-5, Inkling-2, and DeepSeek-V4.1."""
    return (
        is_glm5_fp32_param_name(name)
        or is_inkling2_fp32_param_name(name)
        or is_deepseek_v41_fp32_param_name(name)
    )


def _is_glm5_fp8_expert_module(name: str, module: torch.nn.Module) -> bool:
    """Return True when ``module`` owns 3D routed MoE expert weights eligible for FP8 AG."""
    if (
        bool(getattr(module, "_glm5_fp8_w8a8", False))
        or bool(getattr(module, "_inkling2_fp8_w8a8", False))
        or bool(getattr(module, "_dsv41_fp8_w8a8", False))
    ) and (hasattr(module, "gate_up_proj") and hasattr(module, "down_proj")):
        return True
    cls_name = module.__class__.__name__
    if cls_name in ("GlmMoeDsaExperts", "Inkling2Experts", "DeepseekV41Experts"):
        return True
    parts = name.split(".")
    if "experts" in parts:
        p1 = getattr(module, "gate_up_proj", None)
        p2 = getattr(module, "down_proj", None)
        if (
            isinstance(p1, torch.nn.Parameter)
            and isinstance(p2, torch.nn.Parameter)
            and p1.ndim == 3
            and p2.ndim == 3
        ):
            return True
    return False


def _is_glm5_fp8_dense_linear(name: str, module: torch.nn.Module) -> bool:
    """Return True when ``module`` is an FP8-eligible 2D dense linear."""
    if not isinstance(module, torch.nn.Linear):
        return False
    if getattr(module, "bias", None) is not None:
        return False
    if int(getattr(module, "_glm5_tp_tree_leaves", 1)) > 1:
        return False
    if int(getattr(module, "_dsv41_tp_tree_leaves", 1)) > 1:
        return False
    if bool(getattr(module, "_glm5_fp8_w8a8", False)) or bool(
        getattr(module, "_dsv41_fp8_w8a8", False)
    ):
        return True
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 2:
        return False
    return glm5_is_fp8_linear_name(name, weight.shape)


def _iter_modules(model: Any) -> list[Any]:
    """Return submodules of ``model`` cleanly (supports lightweight test stubs)."""
    modules_fn = getattr(model, "modules", None)
    if callable(modules_fn):
        return list(modules_fn())
    named_fn = getattr(model, "named_modules", None)
    if callable(named_fn):
        return [m for _, m in named_fn()]
    return []


def _iter_fsdp_param_groups(state: Any) -> list[Any]:
    """Return all ``FSDPParamGroup`` instances on ``state`` (multi-group safe for PyTorch 2.13)."""
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is not None:
        return [g for g in groups if g is not None]
    single = getattr(state, "_fsdp_param_group", None)
    return [single] if single is not None else []


def _iter_model_fp8_hooks(model: torch.nn.Module) -> list[_Glm5Fp8AllGatherHook]:
    hooks: list[_Glm5Fp8AllGatherHook] = getattr(model, "_glm5_fp8_ag_hooks", None) or []
    if hooks:
        return list(hooks)
    discovered: list[_Glm5Fp8AllGatherHook] = []
    seen: set[int] = set()
    for submod in _iter_modules(model):
        if not isinstance(submod, FSDPModule):
            continue
        state = submod._get_fsdp_state()
        for group in _iter_fsdp_param_groups(state):
            for fp in group.fsdp_params:
                hook = getattr(fp, "_glm5_fp8_ag_hook", None)
                if isinstance(hook, _Glm5Fp8AllGatherHook) and id(hook) not in seen:
                    seen.add(id(hook))
                    discovered.append(hook)
    return discovered


def _fp8_local_shard_cache_bytes(local_shape: tuple[int, ...]) -> tuple[int, int, int]:
    """Return ``(q_nbytes, tw_nbytes, total_bytes)`` for an eligible 2D/3D FP8 local shard."""
    q_nbytes = int(math.prod(local_shape))
    n_tiles_s = int(local_shape[-2]) // FP8_BLOCK_SIZE
    k_packed_s = (int(local_shape[-1]) + 511) >> 9
    e_s = int(local_shape[0]) if len(local_shape) == 3 else 1
    tw_nbytes = e_s * n_tiles_s * k_packed_s * 4
    return q_nbytes, tw_nbytes, q_nbytes + tw_nbytes


def _validate_fp8_shard_layout_geometry(
    *,
    name: str,
    orig_shape: tuple[int, ...],
    local_shape: tuple[int, ...],
    shard_dim: int,
    world_size: int,
    is_expert: bool,
) -> tuple[bool, str]:
    """Validate 2D Shard(0) / 3D Shard(0|1), even sharding, and 128x128 block alignment."""
    ndim = len(local_shape)
    if ndim not in (2, 3) or len(orig_shape) != ndim or min(local_shape) <= 0:
        return (
            False,
            f"FP8 all-gather expects non-empty 2D/3D shard, got {tuple(local_shape)} for {name}",
        )
    if world_size <= 0:
        return (
            False,
            f"FP8 all-gather expects positive world_size, got {world_size} for {name}",
        )
    if ndim == 3 and shard_dim not in (0, 1):
        return (
            False,
            f"FP8 all-gather supports Shard(0)/Shard(1) for 3D weights, got Shard({shard_dim}) for {name}",
        )
    if ndim == 2 and shard_dim != 0:
        return (
            False,
            f"FP8 all-gather supports Shard(0) for 2D weights, got Shard({shard_dim}) for {name}",
        )
    if orig_shape[shard_dim] % world_size != 0:
        return (
            False,
            f"FP8 all-gather requires even sharding along dim {shard_dim}: "
            f"orig_shape={orig_shape}, world_size={world_size} for {name}",
        )
    expected_local = tuple(
        int(dim) // world_size if idx == shard_dim else int(dim)
        for idx, dim in enumerate(orig_shape)
    )
    if tuple(int(dim) for dim in local_shape) != expected_local:
        return (
            False,
            f"FP8 all-gather local shard shape {tuple(local_shape)} disagrees with "
            f"Shard({shard_dim}) over orig_shape={orig_shape}, world_size={world_size} for {name}",
        )
    n_shard = int(local_shape[-2])
    k_shard = int(local_shape[-1])
    if (n_shard % FP8_BLOCK_SIZE) != 0 or (k_shard % FP8_BLOCK_SIZE) != 0:
        return (
            False,
            f"FP8 all-gather requires complete 128x128 blocks inside every local shard "
            f"(N_shard={n_shard}, K_shard={k_shard}, is_expert={is_expert}) for {name}",
        )
    return True, ""


def _resolve_fp8_shard_layout_and_bytes(
    *,
    name: str,
    orig_shape: tuple[int, ...],
    world_size: int,
    is_expert: bool,
    shard_dim: int | None = None,
) -> tuple[int, tuple[int, ...], int, int, int] | None:
    """Resolve an eligible ``(shard_dim, local_shape, q_nbytes, tw_nbytes, total_bytes)`` or ``None``.

    Shares the exact 2D ``Shard(0)`` / 3D ``Shard(0|1)`` divisibility and 128x128
    block-alignment contract enforced by :func:`_validate_fp8_shard_geometry`
    (never silently falling back to K-dim sharding).
    """
    ndim = len(orig_shape)
    ws = int(world_size)
    if ndim not in (2, 3) or ws <= 0 or min(orig_shape) <= 0:
        return None
    if shard_dim is not None:
        candidate_dims: tuple[int, ...] = (int(shard_dim),)
    elif ndim == 3:
        candidate_dims = (0, 1)
    else:
        candidate_dims = (0,)

    for dim in candidate_dims:
        if dim < 0 or dim >= ndim or orig_shape[dim] % ws != 0:
            continue
        local_shape = tuple(
            int(d) // ws if idx == dim else int(d)
            for idx, d in enumerate(orig_shape)
        )
        ok, _ = _validate_fp8_shard_layout_geometry(
            name=name,
            orig_shape=orig_shape,
            local_shape=local_shape,
            shard_dim=dim,
            world_size=ws,
            is_expert=is_expert,
        )
        if ok:
            q_nbytes, tw_nbytes, total_bytes = _fp8_local_shard_cache_bytes(local_shape)
            return dim, local_shape, q_nbytes, tw_nbytes, total_bytes
    return None


def _validate_fp8_shard_geometry(
    *,
    name: str,
    local: torch.Tensor,
    orig_shape: tuple[int, ...],
    shard_dim: int,
    world_size: int,
    target_device: torch.device,
    is_expert: bool,
) -> tuple[bool, str]:
    """Validate SM100 + 128x128 block-alignment invariants for pre-AG FP8 quantization."""
    if target_device.type != "cuda" or not torch.cuda.is_available():
        return False, f"FP8 all-gather requires CUDA target device, got {target_device} for {name}"
    if not is_sm100(target_device):
        return False, f"FP8 all-gather requires NVIDIA SM100/B200 device, got {target_device} for {name}"
    if local.dtype not in (torch.float32, torch.bfloat16):
        return False, f"FP8 all-gather expects FP32/BF16 master shard, got {local.dtype} for {name}"
    if not local.is_contiguous():
        return False, f"FP8 all-gather expects contiguous local shard for {name}"
    return _validate_fp8_shard_layout_geometry(
        name=name,
        orig_shape=tuple(int(d) for d in orig_shape),
        local_shape=tuple(int(d) for d in local.shape),
        shard_dim=int(shard_dim),
        world_size=int(world_size),
        is_expert=is_expert,
    )


def register_glm5_fp8_all_gather(
    model: torch.nn.Module,
    *,
    gpu_fp8_cache: bool = True,
    include_dense_linears: bool = False,
    optimizer: Any | None = None,
    max_cache_bytes: int | None = None,
    gpu_l2_cache: bool = True,
    max_gpu_l2_cache_bytes: int | None = None,
    bf16_optimizer_states: bool = True,
    prefill_cpu_cache: bool = True,
    is_fp32_param_name_fn: Callable[[str], bool] | None = None,
    demote_offloaded_experts_to_pageable: bool = True,
) -> int:
    """Install FSDP2 FP8 AllGather hooks (and GPU / Two-Level CPU L1 -> GPU L2 cache) on ``model``.

    Must be called after FSDP2 wrapping and weight materialization, and before
    the first forward/unshard. Supports BOTH GPU-resident FSDP2 shards and
    ``CPUOffloadPolicy(pin_memory=True|False)``.

    Args:
        model: FSDP2-wrapped GLM-5.3 (or test) module.
        gpu_fp8_cache: Keep quantized local FP8 shards cached across forward ->
            backward and multi-microbatch steps, refreshing once per optimizer
            step on the next forward unshard.
        include_dense_linears: Also register 128x128-shard-aligned FP8 dense
            linear weights (defaults to ``False`` because routed experts already
            account for ~95.4% of GLM-5.3 parameters in dedicated expert FSDP
            groups, whereas wrapping dozens of tiny dense linears inside
            decoder-layer BF16 groups opts them out of PyTorch's
            ``use_foreach_copy`` fast path and adds host launch skew).
        optimizer: Optional optimizer to hook via
            :func:`hook_optimizer_fp8_cache_invalidation`.
        max_cache_bytes: Optional direct GPU-only HBM cache byte ceiling. Routed
            expert shards are allocated GPU cache budget before dense linears;
            CPU-offloaded shards exceeding the direct GPU ceiling automatically
            use reusable pre-allocated pinned CPU L1 buffers (``0`` GPU quant,
            ``0`` D2H spill with AVX-512), while GPU-resident shards exceeding
            the ceiling use on-the-fly quantization. When ``None`` and
            CPU-offloaded shards are present, automatically keeps direct GPU
            cache if total registered FP8 shard bytes ``<= 8 GiB`` and switches
            to pinned CPU L1 (``gpu_budget=0``) when ``> 8 GiB`` (e.g., 78L 744B).
        gpu_l2_cache: Enable Two-Level GPU HBM L2 slab caching for CPU-L1-backed
            offloaded shards (defaults to ``True`` so standalone SFT keeps 100%
            GPU L2 slab caching). Pass ``False`` in colocated RL so CPU-offloaded
            shards stream directly from pinned CPU L1 (``gpu_l2_slab_bytes == 0``)
            without materializing a persistent GPU L2 slab while vLLM is asleep.
        max_gpu_l2_cache_bytes: Optional GPU HBM L2 cache ceiling for CPU-L1-backed
            offloaded shards (Two-Level CPU L1 -> GPU L2 pass-through: 1x 1B FP8
            H2D on Forward, 0x H2D on Backward recompute/subsequent microbatches).
            When ``None`` and auto-spill activates on a ``>= 140 GiB`` GPU (e.g.,
            B200 ``178 GiB``), automatically derives up to ``24 GiB`` L2 budget
            from ``torch.cuda.get_device_properties(dev).total_memory`` (zero env
            knobs); on ``< 140 GiB`` GPUs or when explicit ``max_cache_bytes`` is
            supplied without ``max_gpu_l2_cache_bytes``, defaults to ``0``.
        bf16_optimizer_states: Forwarded to
            :func:`hook_optimizer_fp8_cache_invalidation` when ``optimizer`` is
            provided.

    Returns:
        Number of FSDP2 parameters registered for FP8 AllGather.
    """
    fp32_name_fn = _is_fp32_contract_param_name if is_fp32_param_name_fn is None else is_fp32_param_name_fn
    expert_targets: dict[int, str] = {}
    dense_targets: dict[int, str] = {}

    for mod_name, submod in model.named_modules():
        if _is_glm5_fp8_expert_module(mod_name, submod):
            for pname, param in submod.named_parameters(recurse=False):
                if pname in _EXPERT_PARAM_NAMES and param.ndim == 3:
                    fqn = f"{mod_name}.{pname}" if mod_name else pname
                    expert_targets[id(param)] = fqn
        elif include_dense_linears and _is_glm5_fp8_dense_linear(mod_name, submod):
            weight = submod.weight
            fqn = f"{mod_name}.weight" if mod_name else "weight"
            if not fp32_name_fn(fqn):
                dense_targets[id(weight)] = fqn

    if not expert_targets and not dense_targets:
        return 0

    pending: list[tuple[Any, _Glm5Fp8AllGatherHook, bool, int]] = []
    seen_param_ids: set[int] = set()
    any_offload = False

    for submod in _iter_modules(model):
        if not isinstance(submod, FSDPModule):
            continue
        state = submod._get_fsdp_state()
        for group in _iter_fsdp_param_groups(state):
            for fp in group.fsdp_params:
                sp_id = id(fp.sharded_param)
                is_expert = sp_id in expert_targets
                is_dense = (not is_expert) and (sp_id in dense_targets)
                if not (is_expert or is_dense):
                    continue
                if sp_id in seen_param_ids:
                    continue
                seen_param_ids.add(sp_id)
                fqn = expert_targets[sp_id] if is_expert else dense_targets[sp_id]

                if group._reset_sharded_params or hasattr(fp, "_unsharded_param"):
                    raise ValueError(
                        f"Install GLM-5 FP8 all-gather before FSDP2's first forward/unshard: {fqn}."
                    )
                if (
                    fp.post_forward_mesh_info is not None
                    and fp.post_forward_mesh_info is not fp.mesh_info
                ):
                    raise ValueError(
                        f"GLM-5 FP8 all-gather does not support partial post-forward resharding: {fqn}."
                    )
                if fp.mp_policy.param_dtype != torch.bfloat16:
                    raise ValueError(
                        f"GLM-5 FP8 all-gather requires MixedPrecisionPolicy(param_dtype=torch.bfloat16), "
                        f"got {fp.mp_policy.param_dtype} for {fqn}."
                    )
                if getattr(fp, "_glm5_fp8_ag_hook", None) is not None:
                    raise ValueError(f"GLM-5 FP8 all-gather is already installed on {fqn}.")

                # Pin/pad CPU shard once BEFORE capturing _sharded_local_tensor so lazy_init's
                # reset_sharded_param() is a no-op and never replaces the local tensor object.
                if not fp._sharded_local_tensor.is_meta:
                    fp.reset_sharded_param()

                local = fp._sharded_local_tensor
                if hasattr(local, "fsdp_pre_all_gather") or hasattr(local, "fsdp_post_all_gather"):
                    raise ValueError(f"An all-gather extension is already installed on {fqn}.")

                orig_shape = tuple(int(d) for d in fp._orig_size)
                shard_dim = int(fp.fsdp_placement.dim)
                world_size = int(fp.shard_mesh_from_root.size())
                is_offloaded = bool(getattr(fp, "offload_to_cpu", False)) or (
                    local.device.type == "cpu"
                )
                target_dev = fp.device if is_offloaded else local.device

                ok, reason = _validate_fp8_shard_geometry(
                    name=fqn,
                    local=local,
                    orig_shape=orig_shape,
                    shard_dim=shard_dim,
                    world_size=world_size,
                    target_device=target_dev,
                    is_expert=is_expert,
                )
                if not ok:
                    if is_expert:
                        raise ValueError(reason)
                    # Dense linears whose FSDP shard splits a 128-row block (e.g., N=2048/32=64)
                    # stay safely on standard BF16 AllGather so 0-ULP is never compromised.
                    continue

                if is_offloaded:
                    any_offload = True

                # Estimate cache bytes for this local shard (1B FP8 + int32 tile words).
                _, _, est_bytes = _fp8_local_shard_cache_bytes(
                    tuple(int(d) for d in local.shape)
                )

                hook = _Glm5Fp8AllGatherHook(
                    param_name=fqn,
                    orig_shape=orig_shape,
                    shard_dim=shard_dim,
                    gpu_fp8_cache=bool(gpu_fp8_cache),
                    offload_to_cpu=is_offloaded,
                    device=target_dev,
                )
                pending.append((fp, hook, is_expert, est_bytes))

    missing_experts = [fqn for pid, fqn in expert_targets.items() if pid not in seen_param_ids]
    if missing_experts:
        raise ValueError(
            "Every selected GLM-5 routed expert parameter must be managed by native FSDP2; "
            f"unmanaged={missing_experts[:4]}"
        )
    if not pending:
        return 0

    # Auto-budget direct GPU cache vs Two-Level (CPU L1 + GPU L2) cache for CPU-offloaded shards.
    effective_max_cache_bytes = max_cache_bytes
    effective_gpu_l2_budget_bytes: int = 0
    total_fp8_shard_bytes = sum(item[3] for item in pending)
    auto_offload_l1_triggered = False

    if gpu_fp8_cache and any_offload:
        if (
            effective_max_cache_bytes is None
            and max_gpu_l2_cache_bytes is not None
        ):
            # Explicit Two-Level L1+L2 opt-in (e.g. small-model test or custom L2 cap):
            # never H2D 4B FP32; keep all offloaded shards on CPU L1 + bounded GPU L2.
            effective_max_cache_bytes = 0
            effective_gpu_l2_budget_bytes = (
                max(0, int(max_gpu_l2_cache_bytes)) if gpu_l2_cache else 0
            )
        elif (
            effective_max_cache_bytes is None
            and total_fp8_shard_bytes > _DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES
        ):
            effective_max_cache_bytes = 0
            auto_offload_l1_triggered = True
            first_offload_dev = next(
                (h.device for _, h, _, _ in pending if h.offload_to_cpu),
                pending[0][1].device,
            )
            effective_gpu_l2_budget_bytes = (
                _auto_offload_gpu_l2_budget_bytes(first_offload_dev)
                if gpu_l2_cache
                else 0
            )
            logger.info(
                "GLM-5 FP8 shard cache auto-budget: total_fp8_shard_bytes=%.2f GiB > %.2f GiB "
                "under CPU offload -> cpu_l1=%d params, gpu_l2_budget=%.2f GiB (gpu_l2_cache=%s).",
                total_fp8_shard_bytes / (1024**3),
                _DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES / (1024**3),
                len(pending),
                effective_gpu_l2_budget_bytes / (1024**3),
                bool(gpu_l2_cache),
            )
        elif effective_max_cache_bytes is not None and max_gpu_l2_cache_bytes is not None:
            effective_gpu_l2_budget_bytes = (
                max(0, int(max_gpu_l2_cache_bytes)) if gpu_l2_cache else 0
            )

    # Apply explicit or auto-derived direct GPU + Two-Level CPU L1 / GPU L2 budgets,
    # prioritizing routed experts first.
    if gpu_fp8_cache and effective_max_cache_bytes is not None:
        if any_offload:
            try:
                from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
                    apply_gpu_numa_affinity,
                )

                # Pin main + worker threads to the GPU-local NUMA node BEFORE
                # preallocate_cpu_cache() so first-touch pinned pages land locally.
                apply_gpu_numa_affinity(all_threads=True)
            except Exception:
                pass
        budget = max(0, int(effective_max_cache_bytes))
        l2_budget = max(0, int(effective_gpu_l2_budget_bytes))
        used = 0
        l2_used = 0
        l2_overflow_params = 0
        l2_overflow_bytes = 0
        l2_slabs_by_dev: dict[torch.device, _GpuL2Slab] = {}
        cpu_l1_slab: _CpuL1Slab | None = None
        demoted_expert_params = 0
        demoted_pinned_bytes = 0
        from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
            _madvise_hugepage as _madvise_thp,
        )

        for fp, hook, is_expert_item, est_bytes in sorted(
            pending, key=lambda item: (0 if item[2] else 1)
        ):
            if used + est_bytes <= budget:
                hook.gpu_fp8_cache = True
                hook.cpu_fp8_cache = False
                hook.gpu_l2_cache = False
                used += est_bytes
            else:
                hook.gpu_fp8_cache = False
                if hook.offload_to_cpu:
                    hook.cpu_fp8_cache = True
                    if demote_offloaded_experts_to_pageable and is_expert_item:
                        freed_pin = demote_offloaded_expert_master_to_pageable_thp(
                            fp, madvise_fn=_madvise_thp
                        )
                        if freed_pin > 0:
                            demoted_expert_params += 1
                            demoted_pinned_bytes += freed_pin
                    local_shape = fp._sharded_local_tensor.shape
                    if cpu_l1_slab is None:
                        cpu_l1_slab = _CpuL1Slab(pin_memory=hook._pin_cpu_cache)
                    cpu_l1_slab.register_hook(hook, local_shape)
                    if (
                        gpu_l2_cache
                        and l2_budget > 0
                        and hook.device.type == "cuda"
                        and l2_used + est_bytes <= l2_budget
                    ):
                        hook.gpu_l2_cache = True
                        slab = l2_slabs_by_dev.get(hook.device)
                        if slab is None:
                            slab = _GpuL2Slab(
                                hook.device,
                                max_bytes=l2_budget,
                                min_free_headroom_bytes=(
                                    _OFFLOAD_GPU_L2_MIN_HEADROOM_BYTES
                                    if auto_offload_l1_triggered
                                    else 0
                                ),
                            )
                            l2_slabs_by_dev[hook.device] = slab
                        slab.register_hook(hook, local_shape)
                        hook._gpu_l2_slab = slab
                        l2_used += est_bytes
                    else:
                        if gpu_l2_cache and l2_budget > 0 and hook.device.type == "cuda":
                            l2_overflow_params += 1
                            l2_overflow_bytes += est_bytes
                        hook.gpu_l2_cache = False
                else:
                    hook.cpu_fp8_cache = False
                    hook.gpu_l2_cache = False

        if demoted_expert_params > 0:
            gc.collect()
            if torch.cuda.is_available() and hasattr(torch._C, "_host_emptyCache"):
                try:
                    torch._C._host_emptyCache()
                except Exception:
                    pass
            logger.info(
                "Demoted %d offloaded FP8 expert FP32 masters (%.2f GiB logical) to pageable THP "
                "and flushed CachingHostAllocator.",
                demoted_expert_params,
                demoted_pinned_bytes / (1024**3),
            )
        if cpu_l1_slab is not None:
            cpu_l1_slab.materialize()
            model._fp8_cpu_l1_slab = cpu_l1_slab
            logger.info(
                "Materialized pow2-optimal FP8 CPU-L1 slab: chunks=%d logical=%.2f GiB "
                "physical_pow2=%.2f GiB.",
                cpu_l1_slab.chunk_count,
                cpu_l1_slab.logical_bytes / (1024**3),
                cpu_l1_slab.physical_pow2_bytes / (1024**3),
            )
        if l2_overflow_params > 0:
            record_degradation(
                "fsdp",
                "gpu_l2_budget_capped",
                (
                    f"FSDP2 GPU L2 FP8 cache budget ({l2_budget / (1024**3):.2f} GiB) excluded "
                    f"{l2_overflow_params} offloaded expert params "
                    f"({l2_overflow_bytes / (1024**3):.2f} GiB) -> streaming from CPU L1."
                ),
                bucket="register_cap",
                severity="warning",
                l2_budget_bytes=int(l2_budget),
                l2_used_bytes=int(l2_used),
                overflow_params=int(l2_overflow_params),
                overflow_bytes=int(l2_overflow_bytes),
            )
        del auto_offload_l1_triggered

    _install_fsdp_multi_input_shard_copy_out_patch()
    if any_offload or gpu_fp8_cache:
        _install_fsdp_offload_fp8_all_gather_patch()

    installed_hooks: list[_Glm5Fp8AllGatherHook] = []
    cpu_prefill_pairs: list[tuple[_Glm5Fp8AllGatherHook, torch.Tensor]] = []
    for fp, hook, _is_expert, _est_bytes in pending:
        local = fp._sharded_local_tensor
        fp._glm5_fp8_ag_hook = hook
        fp.sharded_param._glm5_fp8_ag_hook = hook
        _bind_hook_to_local_tensor(local, hook)
        fp._init_extensions()
        installed_hooks.append(hook)
        if prefill_cpu_cache and hook.cpu_fp8_cache:
            cpu_prefill_pairs.append((hook, local))

    if cpu_prefill_pairs:
        try:
            from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
                apply_gpu_numa_affinity,
                optimal_cpu_offload_threads,
            )

            apply_gpu_numa_affinity(all_threads=True)
            prefill_threads = optimal_cpu_offload_threads()
        except Exception:
            prefill_threads = None
        for hook, local in cpu_prefill_pairs:
            hook.fill_cpu_cache_from_local_cpu(local, num_threads=prefill_threads)

    existing = list(getattr(model, "_glm5_fp8_ag_hooks", ()))
    model._glm5_fp8_ag_hooks = existing + installed_hooks
    model._glm5_fp8_all_gather_enabled = True
    model._fp8_all_gather_enabled = True

    if not getattr(model, "_glm5_fp8_load_sd_hook_installed", False):
        def _on_load_state_dict(mod, _incompatible):
            invalidate_glm5_fp8_weight_cache(mod)

        model.register_load_state_dict_post_hook(_on_load_state_dict)
        model._glm5_fp8_load_sd_hook_installed = True

    if optimizer is not None:
        hook_optimizer_fp8_cache_invalidation(
            optimizer,
            model,
            bf16_optimizer_states=bf16_optimizer_states,
            is_fp32_param_name_fn=is_fp32_param_name_fn,
        )

    return len(installed_hooks)


def prefill_glm5_cpu_fp8_weight_cache(
    model: torch.nn.Module,
    *,
    num_threads: int | None = None,
) -> int:
    """Bulk-quantize all CPU-cached FP8 shards on ``model`` via bit-exact AVX-512 (Step-0 pre-fill)."""
    filled = 0
    for submod in _iter_modules(model):
        if not isinstance(submod, FSDPModule):
            continue
        state = submod._get_fsdp_state()
        for group in _iter_fsdp_param_groups(state):
            for fp in group.fsdp_params:
                hook = getattr(fp, "_glm5_fp8_ag_hook", None)
                if not isinstance(hook, _Glm5Fp8AllGatherHook) or not hook.cpu_fp8_cache:
                    continue
                local = getattr(fp, "_sharded_local_tensor", None)
                if isinstance(local, torch.Tensor) and hook.fill_cpu_cache_from_local_cpu(
                    local, num_threads=num_threads
                ):
                    filled += 1
    return filled


def invalidate_glm5_fp8_weight_cache(
    model: torch.nn.Module,
    *,
    reset_writeback_pending: bool = False,
) -> int:
    """Mark all cached GPU FP8 local shards on ``model`` stale (O(N), non-blocking).

    Safe to invoke right after ``optimizer.step()`` even while
    :mod:`fsdp2_cpu_offload_opt`'s forward-pipelined CPU AdamW is executing in
    the background: each FSDP2 group refreshes its own GPU FP8 cache only after
    ``_FsdpForwardOrderTracker.wait_for_group(group)`` guarantees its CPU update
    has completed. Pass ``reset_writeback_pending=True`` only after draining all
    background offload pipelines (e.g. during checkpoint resume).
    """
    hooks = _iter_model_fp8_hooks(model)
    for hook in hooks:
        hook.invalidate_cache()
        if reset_writeback_pending:
            hook._cpu_writeback_pending = False
    return len(hooks)


def release_glm5_fp8_weight_cache(
    model: torch.nn.Module,
    *,
    gpu_only: bool = False,
) -> int:
    """Drop GPU (and when ``gpu_only=False``, pinned-CPU L1) FP8 shard cache buffers on ``model``."""
    freed = 0
    for hook in _iter_model_fp8_hooks(model):
        freed += hook.release_cache(gpu_only=gpu_only)
    if not gpu_only:
        offload_opt = sys.modules.get(
            "invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt"
        )
        if offload_opt is not None:
            rel_ag = getattr(offload_opt, "release_coalesced_offload_ag_buffers", None)
            if callable(rel_ag):
                rel_ag()
    return freed


def glm5_fp8_cache_stats(model: torch.nn.Module) -> dict[str, int]:
    """Return aggregate GPU, Two-Level L2, and pinned-CPU L1 FP8 shard cache statistics."""
    hooks = _iter_model_fp8_hooks(model)
    seen_slabs: set[int] = set()
    gpu_l2_slab_bytes = 0
    gpu_l2_planned_slab_bytes = 0
    for h in hooks:
        slab = getattr(h, "_gpu_l2_slab", None)
        if slab is not None and id(slab) not in seen_slabs:
            seen_slabs.add(id(slab))
            gpu_l2_planned_slab_bytes += int(slab.planned_bytes)
            if slab.is_materialized:
                gpu_l2_slab_bytes += int(slab.active_bytes)
    return {
        "registered_params": len(hooks),
        "cache_enabled_params": sum(1 for h in hooks if h.gpu_fp8_cache),
        "cpu_cache_enabled_params": sum(1 for h in hooks if h.cpu_fp8_cache),
        "gpu_l2_cache_enabled_params": sum(1 for h in hooks if h.gpu_l2_cache),
        "gpu_l2_slab_bytes": gpu_l2_slab_bytes,
        "gpu_l2_planned_slab_bytes": gpu_l2_planned_slab_bytes,
        "valid_cached_params": sum(
            1
            for h in hooks
            if (
                h._cache_valid
                and (h._cached_qdata_u8 is not None or h._cpu_cached_qdata_u8 is not None)
            )
            or (h._gpu_l2_valid and h._cached_qdata_u8 is not None)
        ),
        "valid_cpu_cached_params": sum(
            1
            for h in hooks
            if h._cache_valid and h.cpu_fp8_cache and h._cpu_cached_qdata_u8 is not None
        ),
        "valid_gpu_l2_cached_params": sum(
            1
            for h in hooks
            if h._gpu_l2_valid and h.gpu_l2_cache and h._cached_qdata_u8 is not None
        ),
        "cached_bytes": sum(h.cached_bytes for h in hooks),
        "cpu_cached_bytes": sum(h.cpu_cached_bytes for h in hooks),
        "cache_hits": sum(h.cache_hits for h in hooks),
        "gpu_l2_hits": sum(h.gpu_l2_hits for h in hooks),
        "cpu_l1_hits": sum(h.cpu_l1_hits for h in hooks),
        "h2d_fp8_transfers": sum(h.h2d_fp8_transfers for h in hooks),
        "cache_misses": sum(h.cache_misses for h in hooks),
        "h2d_bytes_saved": sum(h.h2d_bytes_saved for h in hooks),
        "quant_ops_saved": sum(h.quant_ops_saved for h in hooks),
        "cpu_quant_fills": sum(h.cpu_quant_fills for h in hooks),
        "cpu_d2h_spills": sum(h.cpu_d2h_spills for h in hooks),
    }


def estimate_fp8_gpu_l2_planned_slab_bytes(
    model: torch.nn.Module,
    *,
    fsdp_size: int = 1,
    ep_size: int | None = None,
    expert_fsdp_size: int | None = None,
    expert_shard_dim: int | None = None,
    fsdp_cpu_offload: bool = True,
    gpu_fp8_cache: bool = True,
    gpu_l2_cache: bool = True,
    include_dense_linears: bool = False,
    max_cache_bytes: int | None = None,
    max_gpu_l2_cache_bytes: int | None = None,
    is_fp32_param_name_fn: Callable[[str], bool] | None = None,
    total_hbm_bytes: int | None = None,
    device: torch.device | None = None,
) -> int:
    """Return planned lazy GPU L2 FP8 AllGather slab bytes before or after FSDP2 registration.

    When ``register_glm5_fp8_all_gather`` has already run on ``model``, returns
    ``glm5_fp8_cache_stats(model)["gpu_l2_planned_slab_bytes"]`` directly.
    Otherwise (when called before ``build_parallelize_model`` so partial
    activation offload can reserve HBM for the lazy Step-1 L2 slab), mirrors
    ``register_glm5_fp8_all_gather``'s exact auto-spill and 256B-aligned slab
    sizing over ``model``'s eligible FP8 parameters sharded by ``fsdp_size``
    (for dense linears) and by ``(ep_size, expert_fsdp_size, expert_shard_dim)``
    for routed expert tensors (auto-resolving active VeOmni EP/expert-local FSDP
    topology when ``ep_size`` and ``expert_fsdp_size`` are omitted).
    """
    if _iter_model_fp8_hooks(model):
        return int(glm5_fp8_cache_stats(model)["gpu_l2_planned_slab_bytes"])

    if not (gpu_fp8_cache and gpu_l2_cache and fsdp_cpu_offload):
        return 0

    shard_div = max(1, int(fsdp_size))
    ps_ep_fsdp_size: int | None = None
    if ep_size is not None:
        eff_ep_size = max(1, int(ep_size))
    else:
        eff_ep_size = 1
        try:
            from veomni.distributed import parallel_state as _veomni_ps
        except (ImportError, ModuleNotFoundError):
            _veomni_ps = None
        if _veomni_ps is not None and _veomni_ps.is_parallel_state_initialized():
            _ps = _veomni_ps.get_parallel_state()
            if _ps is not None and bool(getattr(_ps, "ep_enabled", False)):
                cand_ep = int(getattr(_ps, "ep_size", 1) or 1)
                if cand_ep > 1:
                    eff_ep_size = cand_ep
                    cand_ep_fsdp = getattr(_ps, "ep_fsdp_size", None)
                    if cand_ep_fsdp is not None and int(cand_ep_fsdp) >= 1:
                        ps_ep_fsdp_size = int(cand_ep_fsdp)
                    else:
                        ep_fsdp_mesh = getattr(_ps, "ep_fsdp_device_mesh", None)
                        if (
                            ep_fsdp_mesh is not None
                            and hasattr(ep_fsdp_mesh, "mesh_dim_names")
                            and "ep_fsdp" in (ep_fsdp_mesh.mesh_dim_names or ())
                        ):
                            ps_ep_fsdp_size = int(ep_fsdp_mesh["ep_fsdp"].size())

    if expert_fsdp_size is not None:
        eff_expert_fsdp_size = max(1, int(expert_fsdp_size))
    elif eff_ep_size > 1:
        if ps_ep_fsdp_size is not None:
            eff_expert_fsdp_size = max(1, ps_ep_fsdp_size)
        elif shard_div % eff_ep_size == 0:
            eff_expert_fsdp_size = max(1, shard_div // eff_ep_size)
        elif shard_div == 1:
            eff_expert_fsdp_size = 1
        else:
            raise ValueError(
                f"estimate_fp8_gpu_l2_planned_slab_bytes requires fsdp_size ({shard_div}) "
                f"divisible by ep_size ({eff_ep_size}) unless expert_fsdp_size is explicitly provided."
            )
    else:
        eff_expert_fsdp_size = shard_div

    fp32_name_fn = (
        _is_fp32_contract_param_name
        if is_fp32_param_name_fn is None
        else is_fp32_param_name_fn
    )

    items: list[tuple[bool, tuple[int, ...], int, int, int]] = []
    seen_param_ids: set[int] = set()
    for mod_name, submod in model.named_modules():
        if _is_glm5_fp8_expert_module(mod_name, submod):
            for pname, param in submod.named_parameters(recurse=False):
                if pname not in _EXPERT_PARAM_NAMES or param.ndim != 3:
                    continue
                if id(param) in seen_param_ids:
                    continue
                seen_param_ids.add(id(param))
                fqn = f"{mod_name}.{pname}" if mod_name else pname
                if eff_ep_size > 1:
                    if hasattr(param, "to_local") and hasattr(param, "placements"):
                        ep_local_shape = tuple(int(d) for d in param.to_local().shape)
                    else:
                        raw_shape = tuple(int(d) for d in param.shape)
                        if raw_shape[0] % eff_ep_size != 0:
                            continue
                        ep_local_shape = (
                            raw_shape[0] // eff_ep_size,
                            raw_shape[1],
                            raw_shape[2],
                        )
                else:
                    ep_local_shape = tuple(int(d) for d in param.shape)
                resolved = _resolve_fp8_shard_layout_and_bytes(
                    name=fqn,
                    orig_shape=ep_local_shape,
                    world_size=eff_expert_fsdp_size,
                    is_expert=True,
                    shard_dim=expert_shard_dim,
                )
                if resolved is None:
                    continue
                _, local_shape, q_nbytes, tw_nbytes, total_bytes = resolved
                items.append((True, local_shape, q_nbytes, tw_nbytes, total_bytes))
        elif include_dense_linears and _is_glm5_fp8_dense_linear(mod_name, submod):
            weight = submod.weight
            fqn = f"{mod_name}.weight" if mod_name else "weight"
            if fp32_name_fn(fqn) or id(weight) in seen_param_ids:
                continue
            seen_param_ids.add(id(weight))
            resolved_2d = _resolve_fp8_shard_layout_and_bytes(
                name=fqn,
                orig_shape=tuple(int(d) for d in weight.shape),
                world_size=shard_div,
                is_expert=False,
            )
            if resolved_2d is None:
                continue
            _, local_shape_2d, q_nbytes, tw_nbytes, total_bytes = resolved_2d
            items.append((False, local_shape_2d, q_nbytes, tw_nbytes, total_bytes))

    if not items:
        return 0

    total_fp8_shard_bytes = sum(item[4] for item in items)
    effective_max_cache_bytes = max_cache_bytes
    l2_budget = 0
    if effective_max_cache_bytes is None and max_gpu_l2_cache_bytes is not None:
        effective_max_cache_bytes = 0
        l2_budget = max(0, int(max_gpu_l2_cache_bytes))
    elif (
        effective_max_cache_bytes is None
        and total_fp8_shard_bytes > _DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES
    ):
        effective_max_cache_bytes = 0
        eff_dev = (
            torch.device("cuda", torch.cuda.current_device())
            if (device is None and torch.cuda.is_available())
            else device
        )
        l2_budget = _auto_offload_gpu_l2_budget_bytes(
            eff_dev, total_memory_bytes=total_hbm_bytes
        )
    elif effective_max_cache_bytes is not None and max_gpu_l2_cache_bytes is not None:
        l2_budget = max(0, int(max_gpu_l2_cache_bytes))

    if effective_max_cache_bytes is None or l2_budget <= 0:
        return 0

    budget = max(0, int(effective_max_cache_bytes))
    used = 0
    l2_used = 0
    slab_total = 0
    planned_prefix = 0
    for is_expert_item, _shape, q_nbytes, tw_nbytes, est_bytes in sorted(
        items, key=lambda item: (0 if item[0] else 1)
    ):
        del is_expert_item
        if used + est_bytes <= budget:
            used += est_bytes
            continue
        if l2_used + est_bytes <= l2_budget:
            q_off = _align_up_bytes(slab_total)
            tw_off = _align_up_bytes(q_off + q_nbytes)
            end_bytes = _align_up_bytes(tw_off + tw_nbytes)
            slab_total = end_bytes
            if end_bytes <= l2_budget:
                planned_prefix = end_bytes
            l2_used += est_bytes
    return int(planned_prefix)


def _make_weak_ref(obj: Any) -> Callable[[], Any]:
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda _o=obj: _o


def _collect_models_for_optimizer(optimizer: Any) -> list[torch.nn.Module]:
    oid = id(optimizer)
    with _OPT_INVALIDATION_LOCK:
        entry = _OPT_TO_MODELS.get(oid)
        if entry is None:
            return []
        opt_ref, model_refs = entry
        if opt_ref() is not optimizer:
            _OPT_TO_MODELS.pop(oid, None)
            return []
        alive_refs = []
        models: list[torch.nn.Module] = []
        for mref in model_refs:
            m = mref()
            if m is not None:
                alive_refs.append(mref)
                models.append(m)
        _OPT_TO_MODELS[oid] = (opt_ref, alive_refs)
    return models


def _snapshot_cpu_writeback_seqs(optimizers: Sequence[Any]) -> dict[int, int]:
    seqs: dict[int, int] = {}
    seen_models: set[int] = set()
    bwd_pre_seqs: dict[int, int] = {}
    seen_execs: set[int] = set()
    for opt in optimizers:
        if opt is None:
            continue
        opt_candidates = [opt]
        if hasattr(opt, "optimizers_dict") and isinstance(opt.optimizers_dict, dict):
            opt_candidates.extend(opt.optimizers_dict.values())
        for cand in opt_candidates:
            ex = getattr(cand, "_cpu_offload_fwd_pipelined_executor", None)
            if ex is not None and id(ex) not in seen_execs:
                seen_execs.add(id(ex))
                get_bwd = getattr(ex, "get_bwd_pre_writeback_seqs", None)
                if callable(get_bwd):
                    for hid, seq in get_bwd().items():
                        prev = bwd_pre_seqs.get(hid)
                        if prev is None or seq < prev:
                            bwd_pre_seqs[hid] = seq
    for opt in optimizers:
        if opt is None:
            continue
        for m in _collect_models_for_optimizer(opt):
            mid = id(m)
            if mid in seen_models:
                continue
            seen_models.add(mid)
            for h in _iter_model_fp8_hooks(m):
                hid = id(h)
                cur_seq = int(getattr(h, "_cpu_writeback_seq", -1))
                bwd_seq = bwd_pre_seqs.get(hid)
                seqs[hid] = min(cur_seq, bwd_seq) if bwd_seq is not None else cur_seq
    return seqs


def _invalidate_models_for_optimizer(
    optimizer: Any,
    *,
    pre_cpu_writeback_seqs: dict[int, int] | None = None,
) -> int:
    models = _collect_models_for_optimizer(optimizer)
    total = 0
    for m in models:
        if pre_cpu_writeback_seqs is None:
            total += invalidate_glm5_fp8_weight_cache(m)
        else:
            for h in _iter_model_fp8_hooks(m):
                # Preserve freshly CPU-quantized or actively in-flight fused CPU AdamW->FP8
                # writebacks in L1; always invalidate GPU L2 so next Forward refreshes from L1.
                if getattr(h, "cpu_fp8_cache", False) and (
                    getattr(h, "_cpu_writeback_pending", False)
                    or int(getattr(h, "_cpu_writeback_seq", -1))
                    != pre_cpu_writeback_seqs.get(id(h), -1)
                ):
                    inv_l2 = getattr(h, "invalidate_gpu_l2", None)
                    if callable(inv_l2):
                        inv_l2()
                    continue
                h.invalidate_cache()
                total += 1
    return total


def _ensure_forward_pipelined_submit_invalidation_hook() -> None:
    """Hook ``_ForwardPipelinedCpuAdamWExecutor.submit_step`` so cache invalidation runs regardless of call order."""
    global _FWD_EXEC_SUBMIT_PATCHED
    if _FWD_EXEC_SUBMIT_PATCHED:
        return
    try:
        from invariant_kernel.integrations.veomni import (
            fsdp2_cpu_offload_opt as offload_opt,
        )
    except Exception:
        return

    exec_cls = getattr(offload_opt, "_ForwardPipelinedCpuAdamWExecutor", None)
    orig_submit = getattr(exec_cls, "submit_step", None) if exec_cls is not None else None
    if not callable(orig_submit):
        return
    if getattr(orig_submit, "_glm5_fp8_cache_patched", False):
        _FWD_EXEC_SUBMIT_PATCHED = True
        return

    @wraps(orig_submit)
    def _wrapped_submit_step(self_exec, leaf_optimizers, *args, **kwargs):
        opt_ref = getattr(self_exec, "_optimizer_ref", None)
        parent_opt = opt_ref() if callable(opt_ref) else None
        all_opts = [parent_opt, *(leaf_optimizers or ())]
        pre_seqs = _snapshot_cpu_writeback_seqs(all_opts)
        try:
            return orig_submit(self_exec, leaf_optimizers, *args, **kwargs)
        finally:
            if parent_opt is not None:
                _invalidate_models_for_optimizer(parent_opt, pre_cpu_writeback_seqs=pre_seqs)
            for leaf in leaf_optimizers or ():
                _invalidate_models_for_optimizer(leaf, pre_cpu_writeback_seqs=pre_seqs)

    _wrapped_submit_step._glm5_fp8_cache_patched = True  # type: ignore[attr-defined]
    _wrapped_submit_step._original_submit_step = orig_submit  # type: ignore[attr-defined]
    exec_cls.submit_step = _wrapped_submit_step
    _FWD_EXEC_SUBMIT_PATCHED = True


def collect_fp32_optimizer_state_param_ids(
    model: torch.nn.Module,
    *,
    is_fp32_param_name_fn: Callable[[str], bool] | None = None,
) -> frozenset[int]:
    """Return parameter IDs whose CPU AdamW moments stay in exact FP32.

    Preserves exact FP32 ``exp_avg``/``exp_avg_sq`` for FP32-contract GLM-5 and
    Inkling-2 parameters (router gates, DSA indexer ``weights_proj``, AttnRes
    queries, static sconv ``conv1d.weight``, embeddings, ``lm_head``, norms,
    biases, and all 1D parameters) while enabling precision-aware BF16 moments
    (with deterministic AVX-512 stochastic rounding) on 2D/3D expert and linear
    weights (~99.5% of parameters).
    """
    fp32_name_fn = _is_fp32_contract_param_name if is_fp32_param_name_fn is None else is_fp32_param_name_fn
    ids: set[int] = set()
    named_params = getattr(model, "named_parameters", None)
    if not callable(named_params):
        return frozenset()
    for name, param in named_params():
        if not isinstance(param, torch.Tensor):
            continue
        if (
            param.ndim < 2
            or fp32_name_fn(name)
            or name.startswith("gate.")
            or any(
                tok in name
                for tok in (
                    "embed_tokens",
                    "lm_head",
                    ".gate.",
                    "mlp.gate.",
                    "weights_proj",
                )
            )
        ):
            ids.add(id(param))
    return frozenset(ids)


_collect_fp32_optimizer_state_param_ids = collect_fp32_optimizer_state_param_ids


def hook_optimizer_fp8_cache_invalidation(
    optimizer: Any,
    model: torch.nn.Module,
    *,
    bf16_optimizer_states: bool = True,
    is_fp32_param_name_fn: Callable[[str], bool] | None = None,
) -> bool:
    """Hook ``optimizer.step()`` to invalidate ``model``'s GPU FP8 weight cache automatically.

    Uses ``types.MethodType`` wrapping (NOT ``register_step_post_hook``) so
    :func:`fsdp2_cpu_offload_opt._has_optimizer_step_hooks` stays ``False`` and
    forward-order cross-step pipelined CPU ``AdamW`` remains 100% active. Also
    hooks ``_ForwardPipelinedCpuAdamWExecutor.submit_step`` so call ordering
    relative to :func:`configure_cpu_offload_adamw` never matters.

    When ``bf16_optimizer_states=True`` (default), also enables precision-aware
    BF16 ``exp_avg``/``exp_avg_sq`` (with deterministic AVX-512 stochastic
    rounding and FP32 master weights) on CPU-offloaded 2D/3D expert & linear
    param groups while keeping FP32-contract/1D parameters in exact FP32. Has
    no effect on GPU-resident optimizers.
    """
    if optimizer is None:
        return False

    _ensure_forward_pipelined_submit_invalidation_hook()

    if bf16_optimizer_states:
        try:
            from invariant_kernel.integrations.veomni import (
                fsdp2_cpu_offload_opt as offload_opt,
            )

            fp32_ids = collect_fp32_optimizer_state_param_ids(
                model,
                is_fp32_param_name_fn=is_fp32_param_name_fn,
            )
            offload_opt.enable_precision_aware_cpu_adamw_states(
                optimizer,
                state_dtype=torch.bfloat16,
                exclude_param_ids=fp32_ids,
            )
        except Exception as exc:
            logger.warning(
                "enable_precision_aware_cpu_adamw_states(state_dtype=bfloat16) failed "
                "(falling back to FP32 optimizer states; +2x CPU RAM): %s",
                exc,
            )

    opt_targets = [optimizer]
    if hasattr(optimizer, "optimizers_dict") and isinstance(optimizer.optimizers_dict, dict):
        opt_targets.extend(optimizer.optimizers_dict.values())

    with _OPT_INVALIDATION_LOCK:
        for opt_obj in opt_targets:
            oid = id(opt_obj)
            entry = _OPT_TO_MODELS.get(oid)
            if entry is None or entry[0]() is not opt_obj:
                _OPT_TO_MODELS[oid] = (_make_weak_ref(opt_obj), [_make_weak_ref(model)])
            else:
                existing_models = [r() for r in entry[1]]
                if model not in existing_models:
                    entry[1].append(_make_weak_ref(model))

    step_fn = getattr(optimizer, "step", None)
    if callable(step_fn) and not getattr(step_fn, "_glm5_fp8_cache_wrapped", False):
        @wraps(step_fn)
        def _wrapped_step(self_opt, *args, **kwargs):
            pre_seqs = _snapshot_cpu_writeback_seqs((self_opt,))
            try:
                return step_fn(*args, **kwargs)
            finally:
                _invalidate_models_for_optimizer(self_opt, pre_cpu_writeback_seqs=pre_seqs)

        _wrapped_step._glm5_fp8_cache_wrapped = True  # type: ignore[attr-defined]
        _wrapped_step._original_step = step_fn  # type: ignore[attr-defined]
        optimizer.step = types.MethodType(_wrapped_step, optimizer)
    return True


# ---------------------------------------------------------------------------
# Async BF16 D2H Gradient Offload (2x Less PCIe D2H + Fast Vectorized CPU Upcast)
# ---------------------------------------------------------------------------

_Bf16GradViewSpec = (
    tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...], bool]
    | tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...], bool, torch.Tensor | None]
)


def _to_sharded_dtensor_with_dtype(fsdp_param: Any, local_tensor: torch.Tensor) -> DTensor:
    """Wrap ``local_tensor`` as a sharded ``DTensor`` matching ``local_tensor.dtype``."""
    spec = getattr(fsdp_param, "_sharding_spec", None)
    tm = getattr(spec, "tensor_meta", None) if spec is not None else None
    if spec is None or tm is None or tm.dtype == local_tensor.dtype:
        return fsdp_param.to_sharded_dtensor(local_tensor)
    if local_tensor.shape != fsdp_param.sharded_size:
        raise AssertionError(
            f"Expects size {fsdp_param.sharded_size} but got {local_tensor.shape}"
        )
    from dataclasses import replace as dc_replace
    from torch.distributed.tensor._dtensor_spec import TensorMeta

    new_spec = dc_replace(spec, tensor_meta=TensorMeta(tm.shape, tm.stride, local_tensor.dtype))
    return DTensor(local_tensor, new_spec, requires_grad=local_tensor.requires_grad)


_pop_best_fit_host_buf = pop_best_fit_buffer


def _cpu_bf16_to_fp32_copy_or_add(
    dst_f32: torch.Tensor,
    src_bf16: torch.Tensor,
    *,
    accumulate: bool,
    scratch_holder: list[torch.Tensor | None],
    prev_bf16: torch.Tensor | None = None,
    num_threads: int | None = None,
) -> None:
    """Fast vectorized CPU BF16 direct copy, exact MB2 promotion, or MB3+ accumulation (0-ULP).

    Supports four exact 0-ULP modes:
    1. MB1 direct BF16 (``dst.dtype is bfloat16, not accumulate``): non-temporal
       AVX-512 streaming copy (avoids RFO reads on fresh pages; 2.5x less DDR5
       traffic than upcasting to FP32).
    2. MB2 BF16->FP32 promotion (``dst.dtype is float32, prev_bf16 is not None``):
       single-pass AVX-512 ``dst = f32(prev_bf16) + f32(src_bf16)`` with
       non-temporal store (0-ULP identical to FP32 accumulation).
    3. MB3+ FP32 accumulation (``dst.dtype is float32, accumulate=True``):
       single-pass AVX-512 ``dst += f32(src_bf16)`` (fallback: 4 MiB L2-hot
       chunked scratch add).
    4. MB1 FP32 copy (``dst.dtype is float32, not accumulate``): vectorized
       ``dst.copy_(src_bf16)``.
    """
    n = int(dst_f32.numel())
    if n == 0:
        return
    avx_lib: Any = None
    offload_opt_mod: Any = None
    try:
        from invariant_kernel.integrations.veomni import (
            fsdp2_cpu_offload_opt as offload_opt,
        )

        offload_opt_mod = offload_opt
        avx_lib = offload_opt._get_avx512_cpu_offload_lib()
    except Exception:
        avx_lib = None
    threads = max(1, int(torch.get_num_threads() if num_threads is None else num_threads))

    def _record_sq(val: float) -> None:
        if offload_opt_mod is not None:
            offload_opt_mod.record_cpu_grad_l2_sum_sq(dst_f32, val)

    def _invalidate_sq() -> None:
        if offload_opt_mod is not None:
            offload_opt_mod.invalidate_cpu_grad_l2_sum_sq(dst_f32)

    if dst_f32.dtype is torch.bfloat16:
        if accumulate or prev_bf16 is not None:
            raise AssertionError("Accumulating into BF16 grad destination requires FP32 promotion")
        if avx_lib is not None and dst_f32.is_contiguous() and src_bf16.is_contiguous():
            ss = float(avx_lib.bf16_copy_nt_sum_sq(dst_f32.data_ptr(), src_bf16.data_ptr(), n, threads))
            _record_sq(ss)
            return
        dst_f32.copy_(src_bf16)
        _invalidate_sq()
        return

    if prev_bf16 is not None:
        if (
            avx_lib is not None
            and dst_f32.is_contiguous()
            and prev_bf16.is_contiguous()
            and src_bf16.is_contiguous()
        ):
            ss = float(
                avx_lib.bf16_pair_add_to_f32_sum_sq(
                    dst_f32.data_ptr(),
                    prev_bf16.data_ptr(),
                    src_bf16.data_ptr(),
                    n,
                    threads,
                )
            )
            _record_sq(ss)
            return
        if dst_f32.is_contiguous() and prev_bf16.is_contiguous() and src_bf16.is_contiguous():
            chunk = min(n, _BF16_CPU_ADD_CHUNK_ELEMS)
            scratch = scratch_holder[0]
            if scratch is None or int(scratch.numel()) < chunk:
                alloc_n = max(
                    chunk, _BF16_CPU_ADD_CHUNK_ELEMS if n >= _BF16_CPU_ADD_CHUNK_ELEMS else chunk
                )
                scratch = torch.empty((alloc_n,), dtype=torch.float32, device="cpu")
                scratch_holder[0] = scratch
            dst_flat = dst_f32.view(-1)
            prev_flat = prev_bf16.view(-1)
            src_flat = src_bf16.view(-1)
            for off in range(0, n, _BF16_CPU_ADD_CHUNK_ELEMS):
                end = min(off + _BF16_CPU_ADD_CHUNK_ELEMS, n)
                s = scratch[: end - off]
                dst_flat[off:end].copy_(prev_flat[off:end])
                s.copy_(src_flat[off:end])
                dst_flat[off:end].add_(s)
            _invalidate_sq()
            return
        dst_f32.copy_(prev_bf16)
        dst_f32.add_(src_bf16.to(torch.float32))
        _invalidate_sq()
        return

    if not accumulate:
        dst_f32.copy_(src_bf16)
        _invalidate_sq()
        return
    if dst_f32.is_contiguous() and src_bf16.is_contiguous():
        if avx_lib is not None:
            ss = float(
                avx_lib.f32_add_bf16_inplace_sum_sq(dst_f32.data_ptr(), src_bf16.data_ptr(), n, threads)
            )
            _record_sq(ss)
            return
        chunk = min(n, _BF16_CPU_ADD_CHUNK_ELEMS)
        scratch = scratch_holder[0]
        if scratch is None or int(scratch.numel()) < chunk:
            alloc_n = max(chunk, _BF16_CPU_ADD_CHUNK_ELEMS if n >= _BF16_CPU_ADD_CHUNK_ELEMS else chunk)
            scratch = torch.empty((alloc_n,), dtype=torch.float32, device="cpu")
            scratch_holder[0] = scratch
        dst_flat = dst_f32.view(-1)
        src_flat = src_bf16.view(-1)
        for off in range(0, n, _BF16_CPU_ADD_CHUNK_ELEMS):
            end = min(off + _BF16_CPU_ADD_CHUNK_ELEMS, n)
            s = scratch[: end - off]
            s.copy_(src_flat[off:end])
            dst_flat[off:end].add_(s)
        _invalidate_sq()
        return
    dst_f32.add_(src_bf16.to(torch.float32))
    _invalidate_sq()


def _acquire_persistent_bf16_grad_buf(
    sharded_param: torch.Tensor,
    sharded_size: torch.Size,
    madvise_hugepage: Callable[[torch.Tensor], Any] | None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Return a warm NUMA-local THP CPU gradient buffer (zero per-step mmap/munmap churn).

    Reuses a persistent buffer attached to ``sharded_param`` whenever it matches ``dtype``
    and is not currently in use (``slot[1] is False``). Supports both ``bfloat16``
    (``ga == 1``) and ``float32`` (``ga > 1``, eliminating per-step 514 GiB/node
    mmap/page-fault/munmap churn and clipped-vs-unclipped Host-RAM sawtooth drift).
    If the slot is still held by an in-flight optimizer step or external reference,
    allocates a fresh uncached buffer so data aliasing is impossible. Freed deterministically
    by :func:`release_persistent_bf16_grad_buffers`.
    """
    target_shape = tuple(int(d) for d in sharded_size)
    slot = getattr(sharded_param, "_fsdp2_cpu_bf16_grad_slot", None)
    if isinstance(slot, list) and len(slot) == 2:
        buf = slot[0]
        if (
            not slot[1]
            and isinstance(buf, torch.Tensor)
            and buf.device.type == "cpu"
            and buf.dtype is dtype
            and tuple(buf.shape) == target_shape
            and buf.is_contiguous()
        ):
            slot[1] = True
            return buf
        if slot[1]:
            # Previous step's buffer is still referenced; never alias it!
            fresh = torch.empty(target_shape, dtype=dtype, device="cpu")
            if madvise_hugepage is not None:
                madvise_hugepage(fresh)
            return fresh
        # Idle slot had a stale dtype/shape; drop reference before replacing.
        if isinstance(buf, torch.Tensor):
            _invalidate_cpu_grad_l2_sum_sq_if_loaded(buf)
            try:
                delattr(buf, "_fsdp2_cpu_bf16_grad_slot")
            except Exception:
                pass
        slot[0] = None

    buf = torch.empty(target_shape, dtype=dtype, device="cpu")
    if madvise_hugepage is not None:
        madvise_hugepage(buf)
    new_slot: list[Any] = [buf, True]
    try:
        buf._fsdp2_cpu_bf16_grad_slot = new_slot  # type: ignore[attr-defined]
        sharded_param._fsdp2_cpu_bf16_grad_slot = new_slot  # type: ignore[attr-defined]
        with _PERSISTENT_BF16_GRAD_LOCK:
            _PERSISTENT_BF16_GRAD_PARAMS.append(_make_weak_ref(sharded_param))
    except Exception:
        pass
    return buf


def _invalidate_cpu_grad_l2_sum_sq_if_loaded(local: torch.Tensor) -> None:
    offload_opt = sys.modules.get(
        "invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt"
    )
    if offload_opt is not None:
        inv_fn = getattr(offload_opt, "invalidate_cpu_grad_l2_sum_sq", None)
        if callable(inv_fn):
            inv_fn(local)


def mark_persistent_bf16_grad_buf_free(tensor: torch.Tensor | None) -> bool:
    """Mark a persistent CPU BF16 gradient buffer idle once AdamW/MB2/zero_grad finishes reading it."""
    if tensor is None:
        return False
    local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
    slot = getattr(local, "_fsdp2_cpu_bf16_grad_slot", None)
    if isinstance(slot, list) and len(slot) == 2 and slot[0] is local:
        _invalidate_cpu_grad_l2_sum_sq_if_loaded(local)
        slot[1] = False
        return True
    return False


def release_persistent_bf16_grad_buf(tensor: torch.Tensor | None) -> int:
    """Drop a single promoted persistent CPU BF16 gradient buffer so ``ga > 1`` never strands RAM."""
    if tensor is None:
        return 0
    local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
    slot = getattr(local, "_fsdp2_cpu_bf16_grad_slot", None)
    if not (isinstance(slot, list) and len(slot) == 2 and slot[0] is local):
        return 0
    _invalidate_cpu_grad_l2_sum_sq_if_loaded(local)
    freed = int(local.numel()) * int(local.element_size())
    slot[0] = None
    slot[1] = False
    try:
        delattr(local, "_fsdp2_cpu_bf16_grad_slot")
    except Exception:
        pass
    return freed


def release_persistent_bf16_grad_buffers() -> int:
    """Drop all cached persistent CPU BF16 gradient buffers and return freed bytes."""
    with _PERSISTENT_BF16_GRAD_LOCK:
        refs = list(_PERSISTENT_BF16_GRAD_PARAMS)
        _PERSISTENT_BF16_GRAD_PARAMS.clear()
    freed = 0
    seen_slots: set[int] = set()
    for ref in refs:
        param = ref()
        if param is None:
            continue
        slot = getattr(param, "_fsdp2_cpu_bf16_grad_slot", None)
        if isinstance(slot, list) and len(slot) == 2 and id(slot) not in seen_slots:
            seen_slots.add(id(slot))
            buf = slot[0]
            if isinstance(buf, torch.Tensor):
                _invalidate_cpu_grad_l2_sum_sq_if_loaded(buf)
                freed += int(buf.numel()) * int(buf.element_size())
                try:
                    delattr(buf, "_fsdp2_cpu_bf16_grad_slot")
                except Exception:
                    pass
            slot[0] = None
            slot[1] = False
        try:
            delattr(param, "_fsdp2_cpu_bf16_grad_slot")
        except Exception:
            pass
    return freed


class _AsyncBf16GradOffloader:
    """Single-worker FIFO async pinned BF16 D2H -> CPU FP32 gradient offloader/accumulator."""

    def __init__(
        self,
        *,
        pool_size: int = _DEFAULT_BF16_D2H_POOL_SLOTS,
        queue_maxsize: int = _DEFAULT_BF16_D2H_QUEUE_MAXSIZE,
        pin_memory: bool | None = None,
        num_threads: int | None = None,
        small_grad_max_elems: int = _SMALL_BF16_GRAD_MAX_ELEMS,
    ) -> None:
        self._pool_size = max(2, int(pool_size))
        self._queue_maxsize = max(1, int(queue_maxsize))
        self._small_grad_max_elems = max(1, int(small_grad_max_elems))
        self._pin_memory = (
            bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        )
        self._num_threads = num_threads

        self._lock = threading.Lock()
        self._pool_cond = threading.Condition(self._lock)
        # Size-isolated pinned pools so tiny grads (e.g. 393 KiB gate / 12 MiB dense)
        # never borrow or evict 604 MiB / 2.25 GiB MoE expert pinned slots.
        self._small_free_buffers: list[torch.Tensor | None] = [None] * self._pool_size
        self._free_buffers: list[torch.Tensor | None] = [None] * self._pool_size
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self._queue_maxsize)
        self._worker: threading.Thread | None = None
        self._error: BaseException | None = None
        self._scratch: list[torch.Tensor | None] = [None]
        self.enqueued_jobs: int = 0
        self.completed_jobs: int = 0
        self.d2h_bf16_bytes: int = 0

    def _is_small_numel(self, numel: int) -> bool:
        return int(numel) <= self._small_grad_max_elems

    def _pool_for(self, is_small: bool) -> list[torch.Tensor | None]:
        return self._small_free_buffers if is_small else self._free_buffers

    def _ensure_worker_started(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            worker = threading.Thread(
                target=self._worker_loop,
                name="fsdp2-bf16-grad-d2h",
                daemon=True,
            )
            self._worker = worker
            worker.start()

    def _pop_error_locked(self) -> BaseException | None:
        err = self._error
        self._error = None
        return err

    def _check_and_raise_error(self) -> None:
        with self._lock:
            has_err = self._error is not None
        if has_err:
            self._queue.join()
            with self._lock:
                err = self._pop_error_locked()
            if err is not None:
                raise err

    def acquire_buffer(self, numel: int) -> torch.Tensor:
        needed = max(1, int(numel))
        is_small = self._is_small_numel(needed)
        self._check_and_raise_error()
        with self._pool_cond:
            pool = self._pool_for(is_small)
            while not pool and self._error is None:
                self._pool_cond.wait()
            if self._error is None:
                reused = _pop_best_fit_host_buf(pool, needed)
                if reused is not None:
                    return reused
        self._check_and_raise_error()
        try:
            if self._pin_memory:
                offload_opt = sys.modules.get(
                    "invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt"
                )
                if offload_opt is not None:
                    pin_fn = getattr(offload_opt, "_ensure_current_thread_numa_pinned", None)
                    if callable(pin_fn):
                        pin_fn()
            return torch.empty(
                (needed,),
                dtype=torch.bfloat16,
                device="cpu",
                pin_memory=self._pin_memory,
            )
        except BaseException:
            self.release_buffer(None, is_small=is_small)
            raise

    def release_buffer(self, buf: torch.Tensor | None, *, is_small: bool | None = None) -> None:
        if is_small is None:
            resolved_small = (
                self._is_small_numel(int(buf.numel())) if isinstance(buf, torch.Tensor) else False
            )
        else:
            resolved_small = bool(is_small)
        with self._pool_cond:
            self._pool_for(resolved_small).append(buf)
            self._pool_cond.notify_all()

    def enqueue(
        self,
        flat_src_bf16: torch.Tensor,
        views: Sequence[_Bf16GradViewSpec],
        *,
        record_event_fn: Callable[[], Any] | None = None,
        prior_events: Sequence[Any] = (),
        on_complete: Callable[[], None] | None = None,
        on_abort: Callable[[], None] | None = None,
    ) -> Any:
        numel = int(flat_src_bf16.numel())
        if numel == 0 or not views:
            if on_abort is not None:
                try:
                    on_abort()
                except Exception:
                    pass
            self._check_and_raise_error()
            return None
        is_small = self._is_small_numel(numel)
        try:
            host_flat = self.acquire_buffer(numel)
        except BaseException:
            if on_abort is not None:
                try:
                    on_abort()
                except Exception:
                    pass
            raise
        try:
            host_flat[:numel].copy_(flat_src_bf16, non_blocking=True)
            d2h_event = record_event_fn() if record_event_fn is not None else None
        except BaseException:
            self.release_buffer(host_flat, is_small=is_small)
            if on_abort is not None:
                try:
                    on_abort()
                except Exception:
                    pass
            raise
        try:
            self._check_and_raise_error()
            self._ensure_worker_started()
            job = (
                d2h_event,
                tuple(prior_events),
                host_flat,
                is_small,
                tuple(views),
                flat_src_bf16,
                on_complete,
                on_abort,
            )
            self._queue.put(job)
            with self._lock:
                self.enqueued_jobs += 1
                self.d2h_bf16_bytes += numel * 2
        except BaseException:
            self.release_buffer(host_flat, is_small=is_small)
            if on_abort is not None:
                try:
                    on_abort()
                except Exception:
                    pass
            raise
        return d2h_event

    def _worker_loop(self) -> None:
        has_spec_fn: Callable[[], bool] | None = None
        try:
            from invariant_kernel.integrations.veomni import (
                fsdp2_cpu_offload_opt as offload_opt,
            )

            offload_opt._apply_cached_numa_affinity_current_thread()
            scoped_threads = offload_opt._scoped_cpu_threads
            has_spec_fn = getattr(
                offload_opt, "_has_active_speculative_backward_cpu_adamw", None
            )
            if self._num_threads is None:
                opt_fn = getattr(
                    offload_opt,
                    "optimal_pipelined_cpu_adamw_threads",
                    offload_opt.optimal_cpu_offload_threads,
                )
                worker_threads: int | None = min(_MAX_DEFAULT_BF16_D2H_THREADS, max(1, int(opt_fn())))
            else:
                worker_threads = max(1, int(self._num_threads))
        except Exception:
            scoped_threads = None
            worker_threads = self._num_threads
        explicit_thr = self._num_threads is not None

        while True:
            item = self._queue.get()
            if item is _STOP_SENTINEL:
                item = None
                self._queue.task_done()
                break

            (
                d2h_event,
                prior_events,
                host_flat,
                is_small,
                views,
                gpu_ref,
                on_complete,
                on_abort,
            ) = item
            item = None
            committed = False
            try:
                with self._lock:
                    already_failed = self._error is not None
                if not already_failed:
                    for ev in prior_events:
                        if ev is not None:
                            ev.synchronize()
                    if d2h_event is not None:
                        d2h_event.synchronize()
                    gpu_ref = None
                    spec_active = bool(has_spec_fn()) if callable(has_spec_fn) else False
                    eff_threads = _resolve_bf16_grad_d2h_worker_threads(
                        worker_threads,
                        explicit_override=explicit_thr,
                        speculative_bwd_active=spec_active,
                    )

                    def _apply_views() -> None:
                        for spec in views:
                            if len(spec) == 6:
                                dst_local, offset, size, stride, accumulate, prev_bf16 = spec
                            else:
                                dst_local, offset, size, stride, accumulate = spec
                                prev_bf16 = None
                            src_view = torch.as_strided(host_flat, size, stride, offset)
                            _cpu_bf16_to_fp32_copy_or_add(
                                dst_local,
                                src_view,
                                accumulate=accumulate,
                                scratch_holder=self._scratch,
                                prev_bf16=prev_bf16,
                                num_threads=eff_threads,
                            )
                            if prev_bf16 is not None:
                                # Promoted to FP32 on MB2+: free the persistent BF16 buffer
                                # immediately instead of stranding ~257 GiB/node for the rest of the run.
                                release_persistent_bf16_grad_buf(prev_bf16)

                    if scoped_threads is not None:
                        with scoped_threads(eff_threads):
                            _apply_views()
                    else:
                        _apply_views()
                    if on_complete is not None:
                        on_complete()
                    committed = True
                    with self._lock:
                        self.completed_jobs += 1
            except BaseException as exc:
                with self._lock:
                    if self._error is None:
                        self._error = exc
            finally:
                if not committed and on_abort is not None:
                    try:
                        on_abort()
                    except Exception:
                        pass
                on_complete = None
                on_abort = None
                gpu_ref = None
                d2h_event = None
                prior_events = ()
                views = ()
                buf_to_return = host_flat
                host_flat = None
                with self._pool_cond:
                    self._pool_for(is_small).append(buf_to_return)
                    buf_to_return = None
                    self._pool_cond.notify_all()
                self._queue.task_done()

    def drain(self) -> None:
        self._queue.join()
        with self._lock:
            err = self._pop_error_locked()
        if err is not None:
            raise err

    def release_idle_buffers(self) -> None:
        self.drain()
        with self._pool_cond:
            self._small_free_buffers = [None] * len(self._small_free_buffers)
            self._free_buffers = [None] * len(self._free_buffers)
        self._scratch[0] = None


def _get_bf16_grad_offloader(*, create: bool = True) -> _AsyncBf16GradOffloader | None:
    global _GLOBAL_BF16_D2H, _GLOBAL_BF16_D2H_PID
    pid = os.getpid()
    off = _GLOBAL_BF16_D2H
    if off is not None and _GLOBAL_BF16_D2H_PID == pid:
        return off
    if not create:
        return None
    with _GLOBAL_BF16_D2H_LOCK:
        if _GLOBAL_BF16_D2H is None or _GLOBAL_BF16_D2H_PID != pid:
            _GLOBAL_BF16_D2H = _AsyncBf16GradOffloader()
            _GLOBAL_BF16_D2H_PID = pid
        return _GLOBAL_BF16_D2H


def drain_bf16_grad_d2h() -> None:
    """Wait for all pending async BF16 D2H gradient offloads/accumulations to finish."""
    off = _get_bf16_grad_offloader(create=False)
    if off is not None:
        off.drain()


def release_bf16_grad_d2h_buffers() -> bool:
    """Drain pending BF16 D2H jobs and release pooled pinned & persistent BF16 gradient buffers."""
    off = _get_bf16_grad_offloader(create=False)
    released = False
    if off is not None:
        off.release_idle_buffers()
        released = True
    if release_persistent_bf16_grad_buffers() > 0:
        released = True
    return released


def bf16_grad_d2h_stats() -> dict[str, int | bool]:
    """Return telemetry counters for the process-local BF16 D2H gradient offloader."""
    off = _get_bf16_grad_offloader(create=False)
    return {
        "enabled": bool(_BF16_GRAD_D2H_ENABLED),
        "patched": bool(_BF16_GRAD_D2H_PATCHED),
        "enqueued_jobs": 0 if off is None else int(off.enqueued_jobs),
        "completed_jobs": 0 if off is None else int(off.completed_jobs),
        "d2h_bf16_bytes": 0 if off is None else int(off.d2h_bf16_bytes),
    }


def _is_param_bf16_grad_d2h_eligible(
    fsdp_param: Any,
    grad_dtype: torch.dtype,
    orig_dtype: torch.dtype | None,
) -> bool:
    if not getattr(fsdp_param, "offload_to_cpu", False):
        return False
    if grad_dtype is not torch.bfloat16:
        return False
    if orig_dtype is not torch.float32:
        return False
    if bool(getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", None)):
        return False
    existing_grad = getattr(fsdp_param.sharded_param, "grad", None)
    if existing_grad is not None:
        if not isinstance(existing_grad, DTensor):
            return False
        dst_local = existing_grad._local_tensor
        if (
            dst_local.device.type != "cpu"
            or dst_local.dtype not in (torch.float32, torch.bfloat16)
            or not dst_local.is_contiguous()
            or tuple(dst_local.shape) != tuple(fsdp_param.sharded_size)
        ):
            return False
    return True


def _post_reduce_bf16_d2h_offload(
    reduce_output: torch.Tensor,
    padded_unsharded_sizes: Sequence[torch.Size],
    fsdp_params: Sequence[Any],
    world_size: int,
    post_reduce_stream: Any,
    *,
    grad_dtype: torch.dtype,
    orig_dtype: torch.dtype | None,
    d2h_stream: Any = None,
    out_stream_box: list[Any] | None = None,
) -> Any:
    """Copy reduced BF16 shards D2H asynchronously and upcast/accumulate to CPU FP32 off-thread."""
    try:
        from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
            _madvise_hugepage,
        )
    except Exception:
        _madvise_hugepage = None

    eligible_flags = [
        _is_param_bf16_grad_d2h_eligible(fp, grad_dtype, orig_dtype) for fp in fsdp_params
    ]
    reduce_bf16 = (
        reduce_output
        if reduce_output.dtype is torch.bfloat16
        else reduce_output.to(torch.bfloat16)
    )
    need_stock_f32 = not all(eligible_flags)
    reduce_orig = (
        (
            reduce_output
            if (orig_dtype is None or reduce_output.dtype == orig_dtype)
            else reduce_output.to(orig_dtype)
        )
        if need_stock_f32
        else None
    )

    bf16_entries: list[
        tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...], int, bool, torch.Tensor | None]
    ] = []
    fresh_bwd_params: list[tuple[torch.Tensor, torch.Tensor]] = []
    spec_bwd_params: list[tuple[torch.Tensor, torch.Tensor]] = []
    prior_events: list[Any] = []
    seen_prior_event_ids: set[int] = set()
    stock_entries: list[tuple[Any, int]] = []

    flat_grad_offset = 0
    for padded_unsharded_size, fsdp_param, is_elig in zip(
        padded_unsharded_sizes, fsdp_params, eligible_flags
    ):
        padded_sharded_numel = padded_unsharded_size.numel() // world_size
        if is_elig:
            existing_grad = fsdp_param.sharded_param.grad
            prev_bf16: torch.Tensor | None = None
            if existing_grad is not None:
                existing_local = existing_grad._local_tensor
                if existing_local.dtype is torch.bfloat16:
                    # MB2 exact 0-ULP promotion: keep MB1 BF16 grad alive for the
                    # FIFO worker to compute dst_f32 = f32(prev_bf16) + f32(src_bf16).
                    prev_bf16 = existing_local
                    dst_local = torch.empty(
                        fsdp_param.sharded_size, dtype=torch.float32, device="cpu"
                    )
                    if _madvise_hugepage is not None:
                        _madvise_hugepage(dst_local)
                    fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(dst_local)
                    accumulate = True
                else:
                    dst_local = existing_local
                    accumulate = True
            else:
                direct_bf16_ok = bool(
                    getattr(fsdp_param.sharded_param, "_fsdp2_cpu_offload_bf16_grad_ok", False)
                )
                if direct_bf16_ok:
                    # MB1 direct BF16 offload into warm persistent NUMA-local THP grad buffer
                    # (zero FP32 upcast write+read and zero per-step mmap/page-fault/munmap churn!).
                    if getattr(fsdp_param.sharded_param, "grad_dtype", torch.float32) is not None:
                        fsdp_param.sharded_param.grad_dtype = None
                    dst_local = _acquire_persistent_bf16_grad_buf(
                        fsdp_param.sharded_param,
                        fsdp_param.sharded_size,
                        _madvise_hugepage,
                    )
                    fsdp_param.sharded_param.grad = _to_sharded_dtensor_with_dtype(
                        fsdp_param, dst_local
                    )
                else:
                    # MB1 FP32 offload (ga > 1): reuse warm persistent NUMA-local THP FP32 slot
                    # so MB2 accumulates in-place with zero per-step 514 GiB/node mmap/munmap churn
                    # and zero clipped-vs-unclipped Host-RAM sawtooth drift on HostRamGuardrail.
                    dst_local = _acquire_persistent_bf16_grad_buf(
                        fsdp_param.sharded_param,
                        fsdp_param.sharded_size,
                        _madvise_hugepage,
                        dtype=torch.float32,
                    )
                    fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(dst_local)
                accumulate = False

            prior_ev = getattr(fsdp_param, "grad_offload_event", None)
            if prior_ev is not None:
                fsdp_param.grad_offload_event = None
                ev_id = id(prior_ev)
                if ev_id not in seen_prior_event_ids:
                    seen_prior_event_ids.add(ev_id)
                    prior_events.append(prior_ev)

            numel = int(dst_local.numel())
            if numel > 0:
                bf16_entries.append(
                    (
                        dst_local,
                        flat_grad_offset,
                        tuple(fsdp_param.sharded_size),
                        tuple(fsdp_param.contiguous_sharded_stride),
                        numel,
                        accumulate,
                        prev_bf16,
                    )
                )
                if fsdp_param.sharded_param.grad is not None:
                    spec_bwd_params.append(
                        (fsdp_param.sharded_param, fsdp_param.sharded_param.grad)
                    )
                    if not accumulate:
                        fresh_bwd_params.append(
                            (fsdp_param.sharded_param, fsdp_param.sharded_param.grad)
                        )
        else:
            stock_entries.append((fsdp_param, flat_grad_offset))
        flat_grad_offset += padded_sharded_numel

    use_d2h_stream = (
        d2h_stream is not None
        and reduce_bf16.device.type == "cuda"
        and d2h_stream != post_reduce_stream
        and bool(bf16_entries)
    )
    copy_stream = d2h_stream if use_d2h_stream else post_reduce_stream
    if use_d2h_stream:
        post_div_ev = post_reduce_stream.record_event()
        d2h_stream.wait_event(post_div_ev)
    if prior_events and hasattr(copy_stream, "wait_event"):
        for prior_ev in prior_events:
            copy_stream.wait_event(prior_ev)

    d2h_done_event: Any = None
    if bf16_entries:
        copy_start = min(e[1] for e in bf16_entries)
        copy_end = max(e[1] + e[4] for e in bf16_entries)
        flat_src = reduce_bf16[copy_start:copy_end]
        rel_views: tuple[_Bf16GradViewSpec, ...] = tuple(
            (dst_local, offset - copy_start, size, stride, accumulate, prev_bf16)
            for dst_local, offset, size, stride, _, accumulate, prev_bf16 in bf16_entries
        )
        offloader = _get_bf16_grad_offloader(create=True)
        assert offloader is not None
        on_complete: Callable[[], None] | None = None
        on_abort: Callable[[], None] | None = None
        offload_opt = sys.modules.get(
            "invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt"
        )
        if fresh_bwd_params:
            if offload_opt is not None and offload_opt._has_active_backward_overlapped_cpu_adamw():
                bwd_cb = offload_opt._prepare_backward_overlapped_adamw_for_params(
                    fresh_bwd_params
                )
                if bwd_cb is not None:
                    on_complete, on_abort = bwd_cb
            # Any fresh BF16 grad not detached above is still being filled
            # asynchronously by _AsyncBf16GradOffloader; tag it so
            # FSDPParamGroup.post_backward can never steal it before D2H finishes.
            for sp, g_ref in fresh_bwd_params:
                if sp.grad is g_ref:
                    try:
                        g_ref._glm5_bf16_d2h_async = True
                    except Exception:
                        pass
        if (
            on_complete is None
            and spec_bwd_params
            and offload_opt is not None
            and offload_opt._has_active_speculative_backward_cpu_adamw()
        ):
            spec_cb = offload_opt._prepare_speculative_backward_adamw_for_params(
                spec_bwd_params
            )
            if spec_cb is not None:
                on_complete, on_abort = spec_cb
            for sp, g_ref in spec_bwd_params:
                if sp.grad is g_ref:
                    try:
                        g_ref._glm5_bf16_d2h_async = True
                    except Exception:
                        pass
        if use_d2h_stream:
            d2h_ok = False
            try:
                with torch.cuda.stream(d2h_stream):
                    d2h_done_event = offloader.enqueue(
                        flat_src,
                        rel_views,
                        record_event_fn=d2h_stream.record_event,
                        prior_events=prior_events,
                        on_complete=on_complete,
                        on_abort=on_abort,
                    )
                reduce_bf16.record_stream(d2h_stream)
                d2h_ok = True
            finally:
                if not d2h_ok:
                    d2h_stream.synchronize()
        else:
            d2h_done_event = offloader.enqueue(
                flat_src,
                rel_views,
                record_event_fn=post_reduce_stream.record_event,
                prior_events=prior_events,
                on_complete=on_complete,
                on_abort=on_abort,
            )

    if stock_entries:
        assert reduce_orig is not None
        for fsdp_param, offset in stock_entries:
            new_sharded_grad = torch.as_strided(
                reduce_orig,
                size=fsdp_param.sharded_size,
                stride=fsdp_param.contiguous_sharded_stride,
                storage_offset=offset,
            )
            to_accumulate = fsdp_param.sharded_param.grad is not None
            if fsdp_param.offload_to_cpu:
                has_hook = bool(
                    getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", None)
                )
                non_blocking = fsdp_param.pin_memory and not to_accumulate and not has_hook
                new_sharded_grad = new_sharded_grad.to(
                    torch.device("cpu"), non_blocking=non_blocking
                )
                if non_blocking:
                    fsdp_param.grad_offload_event = post_reduce_stream.record_event()
            if to_accumulate:
                fsdp_param.sharded_param.grad._local_tensor += new_sharded_grad
            else:
                fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(new_sharded_grad)
            for hook in (
                getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", {}) or {}
            ).values():
                hook(fsdp_param.sharded_param)

    if use_d2h_stream and d2h_done_event is not None:
        if not stock_entries:
            if out_stream_box is not None:
                out_stream_box[0] = d2h_stream
            return d2h_done_event
        post_reduce_stream.wait_event(d2h_done_event)
    if out_stream_box is not None:
        out_stream_box[0] = post_reduce_stream
    return post_reduce_stream.record_event()


def install_fsdp2_bf16_grad_d2h_patch(*, enabled: bool = True) -> dict[str, bool]:
    """Idempotently install/toggle 2x-smaller async BF16 D2H gradient offload for FSDP2.

    Composes cleanly with :mod:`fsdp2_cpu_offload_opt`:
      - Ensures ``fsdp2_cpu_offload_opt.install_fsdp2_async_grad_acc_patch`` is
        installed underneath so our BF16 D2H wrapper handles both MB1 and MB2+
        for BF16-grad parameters while delegating FP32-grad parameters (router
        gate, indexer ``weights_proj``) to exact FP32 D2H.
      - Hooks ``finalize_backward`` (while ``fsdp2_cpu_offload_opt``'s
        ``drain_async_cpu_grad_acc`` and ``release_async_cpu_grad_acc_buffers``
        delegate directly to ``drain_bf16_grad_d2h`` /
        ``release_bf16_grad_d2h_buffers``) so ``clip_grad_norm_``,
        ``optimizer.step()``, and ``optimizer.zero_grad()`` are always race-free.
    """
    global _BF16_GRAD_D2H_ENABLED, _BF16_GRAD_D2H_PATCHED
    _BF16_GRAD_D2H_ENABLED = bool(enabled)
    status = {
        "enabled": _BF16_GRAD_D2H_ENABLED,
        "foreach_reduce_patched": False,
        "finalize_backward_patched": False,
    }

    if not enabled and not _BF16_GRAD_D2H_PATCHED:
        return status

    # Install fsdp2_cpu_offload_opt underneath first so ordering never bypasses BF16 D2H.
    try:
        from invariant_kernel.integrations.veomni import (
            fsdp2_cpu_offload_opt as offload_opt,
        )

        offload_opt.install_fsdp2_async_grad_acc_patch()
    except Exception:
        pass

    from torch.distributed.fsdp._fully_shard import (
        _fsdp_collectives as fsdp_collectives,
        _fsdp_param_group as fsdp_param_group,
    )

    orig_foreach_reduce = fsdp_collectives.foreach_reduce
    if getattr(orig_foreach_reduce, "_glm5_bf16_d2h_patched", False):
        status["foreach_reduce_patched"] = True
    else:
        @torch.no_grad()
        @wraps(orig_foreach_reduce)
        def _patched_foreach_reduce(
            fsdp_params,
            unsharded_grads,
            reduce_scatter_group,
            reduce_scatter_stream,
            reduce_scatter_comm,
            orig_dtype,
            reduce_dtype,
            device,
            gradient_divide_factor,
            all_reduce_group,
            all_reduce_stream,
            all_reduce_grads,
            partial_reduce_output,
            all_reduce_hook,
            force_sum_reduction_for_comms=False,
        ):
            if (
                not _BF16_GRAD_D2H_ENABLED
                or not unsharded_grads
                or device.type != "cuda"
                or (all_reduce_group is not None and not all_reduce_grads)
            ):
                return orig_foreach_reduce(
                    fsdp_params,
                    unsharded_grads,
                    reduce_scatter_group,
                    reduce_scatter_stream,
                    reduce_scatter_comm,
                    orig_dtype,
                    reduce_dtype,
                    device,
                    gradient_divide_factor,
                    all_reduce_group,
                    all_reduce_stream,
                    all_reduce_grads,
                    partial_reduce_output,
                    all_reduce_hook,
                    force_sum_reduction_for_comms,
                )

            grad_dtype = unsharded_grads[0].dtype
            resolved_reduce_dtype = reduce_dtype or grad_dtype
            d2h_elig_dtype = (
                torch.bfloat16
                if (grad_dtype is torch.bfloat16 or resolved_reduce_dtype is torch.bfloat16)
                else resolved_reduce_dtype
            )
            if not any(
                _is_param_bf16_grad_d2h_eligible(fp, d2h_elig_dtype, orig_dtype)
                for fp in fsdp_params
            ):
                return orig_foreach_reduce(
                    fsdp_params,
                    unsharded_grads,
                    reduce_scatter_group,
                    reduce_scatter_stream,
                    reduce_scatter_comm,
                    orig_dtype,
                    reduce_dtype,
                    device,
                    gradient_divide_factor,
                    all_reduce_group,
                    all_reduce_stream,
                    all_reduce_grads,
                    partial_reduce_output,
                    all_reduce_hook,
                    force_sum_reduction_for_comms,
                )

            grad_dtypes = {g.dtype for g in unsharded_grads}
            if len(grad_dtypes) != 1:
                fsdp_collectives._raise_assert_with_print(
                    f"FSDP reduce-scatter expects uniform gradient dtype but got {grad_dtypes}"
                )
            (
                predivide_factor,
                postdivide_factor,
                reduce_scatter_op,
                all_reduce_op,
            ) = fsdp_collectives._get_gradient_divide_factors(
                reduce_scatter_group,
                all_reduce_group,
                resolved_reduce_dtype,
                device.type,
                gradient_divide_factor,
                force_sum_reduction_for_comms,
            )

            world_size = 1 if reduce_scatter_group is None else reduce_scatter_group.size()
            device_handle = fsdp_collectives._get_device_handle(device.type)
            current_stream = device_handle.current_stream()

            direct_rs_copied = False
            if (
                world_size > 1
                and any(fp.fsdp_placement.dim != 0 for fp in fsdp_params)
                and all(
                    grad.dtype == resolved_reduce_dtype
                    and grad.is_contiguous()
                    and (grad.size(fp.fsdp_placement.dim) % world_size) == 0
                    for fp, grad in zip(fsdp_params, unsharded_grads)
                )
            ):
                padded_unsharded_sizes = tuple(grad.size() for grad in unsharded_grads)
                reduce_scatter_input_numel = sum(s.numel() for s in padded_unsharded_sizes)
                reduce_scatter_output_numel = reduce_scatter_input_numel // world_size
                reduce_scatter_input = reduce_scatter_comm.allocate(
                    (reduce_scatter_input_numel,),
                    dtype=resolved_reduce_dtype,
                    device=device,
                )
                direct_rs_copied = _try_direct_rs_copy_in_shard_dim(
                    fsdp_params,
                    unsharded_grads,
                    reduce_scatter_input,
                    world_size,
                )

            if not direct_rs_copied:
                if world_size > 1:
                    for i, (fsdp_param, unsharded_grad) in enumerate(
                        zip(fsdp_params, unsharded_grads)
                    ):
                        if (shard_dim := fsdp_param.fsdp_placement.dim) == 0:
                            continue
                        if unsharded_grad.size(shard_dim) % world_size != 0:
                            raise AssertionError(
                                f"Shard({shard_dim}) requires even sharding: "
                                f"{unsharded_grad.size()=} {world_size=}"
                            )
                        chunks = torch.chunk(unsharded_grad, world_size, dim=shard_dim)
                        unsharded_grads[i] = torch.cat(chunks, dim=0)

                padded_unsharded_sizes = tuple(
                    fsdp_collectives._get_dim0_padded_size(grad.size(), world_size)
                    for grad in unsharded_grads
                )
                reduce_scatter_input_numel = sum(s.numel() for s in padded_unsharded_sizes)
                reduce_scatter_output_numel = reduce_scatter_input_numel // world_size
                reduce_scatter_input = reduce_scatter_comm.allocate(
                    (reduce_scatter_input_numel,),
                    dtype=resolved_reduce_dtype,
                    device=device,
                )

                fsdp_collectives.foreach_reduce_scatter_copy_in(
                    unsharded_grads, reduce_scatter_input, world_size
                )
            unsharded_grads.clear()
            reduce_scatter_stream.wait_stream(current_stream)
            all_reduce_input = None
            all_reduce_event = None

            with device_handle.stream(reduce_scatter_stream):
                reduce_output = reduce_scatter_comm.allocate(
                    (reduce_scatter_output_numel,),
                    dtype=resolved_reduce_dtype,
                    device=device,
                )
                fsdp_collectives._div_if_needed(reduce_scatter_input, predivide_factor)
                if world_size > 1:
                    reduce_scatter_comm(
                        output_tensor=reduce_output,
                        input_tensor=reduce_scatter_input,
                        group=reduce_scatter_group,
                        op=reduce_scatter_op,
                    )
                else:
                    if gradient_divide_factor is not None:
                        reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)
                    else:
                        reduce_output.copy_(reduce_scatter_input)
                reduce_scatter_event = reduce_scatter_stream.record_event()
                post_reduce_stream = reduce_scatter_stream
                if all_reduce_group is not None:
                    if partial_reduce_output is not None:
                        reduce_output += partial_reduce_output
                    post_reduce_stream = all_reduce_stream
                    if world_size >= 1:
                        all_reduce_stream.wait_stream(reduce_scatter_stream)
                    else:
                        all_reduce_stream.wait_stream(current_stream)
                    with device_handle.stream(all_reduce_stream):
                        dist.all_reduce(
                            reduce_output,
                            group=all_reduce_group,
                            op=all_reduce_op,
                        )
                        all_reduce_input = reduce_output
                        all_reduce_event = all_reduce_stream.record_event()

            if all_reduce_hook is not None:
                post_reduce_stream = all_reduce_stream
                all_reduce_stream.wait_stream(reduce_scatter_stream)
                with device_handle.stream(all_reduce_stream):
                    all_reduce_hook(reduce_output)

            d2h_stream: Any = None
            if device.type == "cuda":
                offload_opt = sys.modules.get(
                    "invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt"
                )
                get_d2h = (
                    getattr(offload_opt, "_get_grad_d2h_stream", None)
                    if offload_opt is not None
                    else None
                )
                if callable(get_d2h):
                    d2h_stream = get_d2h(device)
            out_stream_box: list[Any] = [post_reduce_stream]
            with device_handle.stream(post_reduce_stream):
                fsdp_collectives._div_if_needed(reduce_output, postdivide_factor)
                # Key win: DO NOT upcast reduce_output to orig_dtype=float32 on GPU!
                post_reduce_event = _post_reduce_bf16_d2h_offload(
                    reduce_output=reduce_output,
                    padded_unsharded_sizes=padded_unsharded_sizes,
                    fsdp_params=fsdp_params,
                    world_size=world_size,
                    post_reduce_stream=post_reduce_stream,
                    grad_dtype=d2h_elig_dtype,
                    orig_dtype=orig_dtype,
                    d2h_stream=d2h_stream,
                    out_stream_box=out_stream_box,
                )
            out_post_reduce_stream = out_stream_box[0]

            return (
                reduce_scatter_input,
                reduce_scatter_event,
                out_post_reduce_stream,
                post_reduce_event,
                all_reduce_input,
                all_reduce_event,
                None,
            )

        _patched_foreach_reduce._glm5_bf16_d2h_patched = True  # type: ignore[attr-defined]
        _patched_foreach_reduce._original_foreach_reduce = orig_foreach_reduce  # type: ignore[attr-defined]
        fsdp_collectives.foreach_reduce = _patched_foreach_reduce
        fsdp_param_group.foreach_reduce = _patched_foreach_reduce
        status["foreach_reduce_patched"] = True

    param_group_cls = getattr(fsdp_param_group, "FSDPParamGroup", None)
    if param_group_cls is not None and hasattr(param_group_cls, "finalize_backward"):
        orig_finalize = param_group_cls.finalize_backward
        if getattr(orig_finalize, "_glm5_bf16_d2h_patched", False):
            status["finalize_backward_patched"] = True
        else:
            @wraps(orig_finalize)
            def _patched_finalize_backward(self):
                result = orig_finalize(self)
                drain_bf16_grad_d2h()
                return result

            _patched_finalize_backward._glm5_bf16_d2h_patched = True  # type: ignore[attr-defined]
            _patched_finalize_backward._original_finalize_backward = orig_finalize  # type: ignore[attr-defined]
            param_group_cls.finalize_backward = _patched_finalize_backward
            status["finalize_backward_patched"] = True

    _BF16_GRAD_D2H_PATCHED = bool(
        status["foreach_reduce_patched"] and status["finalize_backward_patched"]
    )
    return status


# ---------------------------------------------------------------------------
# FSDP2 Comm Overlap & Reduce-Scatter Policy Helper
# ---------------------------------------------------------------------------


def _estimate_fsdp_group_unsharded_bytes(group: Any) -> int:
    total = 0
    ws = int(getattr(getattr(group, "mesh_info", None), "shard_mesh_size", 1) or 1)
    for fp in getattr(group, "fsdp_params", ()) or ():
        orig_size = getattr(fp, "_orig_size", None)
        sp = getattr(fp, "sharded_param", None)
        elem_size = int(sp.element_size()) if isinstance(sp, torch.Tensor) else 4
        if orig_size is not None:
            total += int(orig_size.numel()) * elem_size
        elif isinstance(sp, torch.Tensor):
            total += int(sp.numel()) * ws * elem_size
    return total


def _groups_compatible_for_fp32_coalesce(ref_group: Any, cand_group: Any) -> bool:
    """Return True when ``cand_group`` can safely coalesce into ``ref_group``'s FSDP2 domain."""
    if getattr(cand_group, "_reset_sharded_params", False) or hasattr(cand_group, "_reduce_dtype"):
        return False
    if not getattr(cand_group, "fsdp_params", None):
        return False
    ref_mi = getattr(ref_group, "mesh_info", None)
    cand_mi = getattr(cand_group, "mesh_info", None)
    if ref_mi is None or cand_mi is None or type(ref_mi) is not type(cand_mi):
        return False
    if getattr(ref_mi, "shard_process_group", None) is not getattr(
        cand_mi, "shard_process_group", None
    ):
        return False
    if getattr(ref_mi, "replicate_process_group", None) is not getattr(
        cand_mi, "replicate_process_group", None
    ):
        return False
    ref_off = getattr(ref_group, "offload_policy", None)
    cand_off = getattr(cand_group, "offload_policy", None)
    if type(ref_off) is not type(cand_off):
        return False
    if getattr(ref_off, "pin_memory", None) != getattr(cand_off, "pin_memory", None):
        return False
    if getattr(ref_group, "device", None) != getattr(cand_group, "device", None):
        return False
    if getattr(ref_group, "gradient_divide_factor", None) != getattr(
        cand_group, "gradient_divide_factor", None
    ):
        return False
    if bool(getattr(ref_group, "reduce_grads", True)) != bool(
        getattr(cand_group, "reduce_grads", True)
    ):
        return False
    if bool(getattr(ref_group, "reshard_after_backward", True)) != bool(
        getattr(cand_group, "reshard_after_backward", True)
    ):
        return False
    if bool(getattr(ref_group, "reduce_scatter_unused_params", False)) != bool(
        getattr(cand_group, "reduce_scatter_unused_params", False)
    ):
        return False
    if bool(getattr(ref_group, "force_sum_reduction_for_comms", False)) != bool(
        getattr(cand_group, "force_sum_reduction_for_comms", False)
    ):
        return False
    return True


def _coalesce_small_fp32_groups_to_root(
    model: torch.nn.Module,
    *,
    small_fp32_group_max_bytes: int,
    max_total_bytes: int = _MAX_COALESCED_FP32_GROUP_BYTES,
) -> tuple[int, int, int]:
    """Collapse per-layer tiny FP32 ``FSDPParamGroup``s into one root-level FP32 group.

    Eliminates ``N - 1`` tiny 32-rank cross-node ``AllGather`` and ``ReduceScatter``
    straggler barriers (e.g. 75 ``mlp.gate.weight`` + 21 ``indexer.weights_proj.weight``
    groups on GLM-5.3 744B, totaling only ``~466 MiB`` FP32 unsharded) while
    preserving exact 0-ULP FP32 forward weights and bit-identical gradients.

    Returns ``(groups_coalesced_from, groups_coalesced_to, params_coalesced)``.
    """
    if not isinstance(model, FSDPModule):
        return 0, 0, 0
    root_state = model._get_fsdp_state()
    if getattr(root_state, "_is_root", None) is not None:
        return 0, 0, 0
    root_groups = getattr(root_state, "_fsdp_param_groups", None)
    if not isinstance(root_groups, list):
        return 0, 0, 0
    root_modules = getattr(root_state, "_modules", None)
    if not root_modules or len(root_modules) != 1:
        return 0, 0, 0

    root_ref: Any | None = root_groups[0] if root_groups else None
    if root_ref is not None and (
        getattr(root_ref, "_reset_sharded_params", False) or hasattr(root_ref, "_reduce_dtype")
    ):
        return 0, 0, 0

    # Reuse an existing compatible FP32 group on root if present.
    existing_root_fp32: Any | None = None
    for rg in root_groups:
        mp = getattr(rg, "mp_policy", None)
        if mp is not None and mp.param_dtype in (None, torch.float32):
            if root_ref is None or _groups_compatible_for_fp32_coalesce(root_ref, rg):
                existing_root_fp32 = rg
                break

    eligible_children: list[tuple[Any, Any, int]] = []
    seen_states: set[int] = {id(root_state)}
    total_bytes = (
        _estimate_fsdp_group_unsharded_bytes(existing_root_fp32)
        if existing_root_fp32 is not None
        else 0
    )
    ref_fp32_mp: Any | None = (
        getattr(existing_root_fp32, "mp_policy", None) if existing_root_fp32 is not None else None
    )

    for submod in _iter_modules(model):
        if submod is model or not isinstance(submod, FSDPModule):
            continue
        child_state = submod._get_fsdp_state()
        if id(child_state) in seen_states:
            continue
        seen_states.add(id(child_state))
        if getattr(child_state, "_is_root", None) is not None:
            continue
        child_groups = getattr(child_state, "_fsdp_param_groups", None)
        if not isinstance(child_groups, list):
            continue
        for grp in child_groups:
            mp = getattr(grp, "mp_policy", None)
            if mp is None or mp.param_dtype not in (None, torch.float32):
                continue
            gbytes = _estimate_fsdp_group_unsharded_bytes(grp)
            if not (0 < gbytes <= int(small_fp32_group_max_bytes)):
                continue
            if root_ref is None:
                if getattr(grp, "_reset_sharded_params", False) or hasattr(grp, "_reduce_dtype"):
                    continue
                if not getattr(grp, "fsdp_params", None):
                    continue
                root_ref = grp
            elif not _groups_compatible_for_fp32_coalesce(root_ref, grp):
                continue
            if ref_fp32_mp is None:
                ref_fp32_mp = mp
            elif (
                mp.param_dtype != ref_fp32_mp.param_dtype
                or mp.reduce_dtype != ref_fp32_mp.reduce_dtype
            ):
                continue
            if total_bytes + gbytes > int(max_total_bytes):
                continue
            eligible_children.append((child_state, grp, gbytes))
            total_bytes += gbytes

    total_sources = len(eligible_children) + (1 if existing_root_fp32 is not None else 0)
    if total_sources < 2 or not eligible_children:
        return 0, 0, 0

    if existing_root_fp32 is not None:
        target_group = existing_root_fp32
        sources_to_merge = eligible_children
    else:
        first_state, target_group, _ = eligible_children[0]
        first_state._fsdp_param_groups.remove(target_group)
        target_group.modules = root_modules
        root_groups.append(target_group)
        sources_to_merge = eligible_children[1:]

    for src_state, src_grp, _ in sources_to_merge:
        target_group.fsdp_params.extend(src_grp.fsdp_params)
        src_state._fsdp_param_groups.remove(src_grp)

    target_group.post_forward_mesh_info = None
    for fp in target_group.fsdp_params:
        fp.post_forward_mesh_info = None

    return total_sources, 1, len(target_group.fsdp_params)


def _find_decoder_layer_blocks(model: torch.nn.Module) -> list[Any]:
    """Locate FSDP2-wrapped decoder layers on CausalLM or VLM models."""
    candidates = [
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(model, "layers", None),
    ]
    for seq in candidates:
        if isinstance(seq, (torch.nn.ModuleList, list, tuple)) and len(seq) >= 1:
            if all(isinstance(b, FSDPModule) for b in seq):
                return list(seq)
    return []


def _prune_emptied_fsdp_prefetch_references(model: torch.nn.Module) -> int:
    """Remove emptied FSDP2 submodules/states (0 param groups) from prefetch lists."""
    pruned = 0
    seen_states: set[int] = set()
    for submod in _iter_modules(model):
        if not isinstance(submod, FSDPModule):
            continue
        fsdp_mods = getattr(submod, "_fsdp_modules", None)
        if isinstance(fsdp_mods, list) and fsdp_mods:
            kept_mods = [
                m
                for m in fsdp_mods
                if not (
                    isinstance(m, FSDPModule)
                    and len(_iter_fsdp_param_groups(m._get_fsdp_state())) == 0
                )
            ]
            if len(kept_mods) != len(fsdp_mods):
                pruned += len(fsdp_mods) - len(kept_mods)
                submod._fsdp_modules = kept_mods
        state = submod._get_fsdp_state()
        if id(state) in seen_states:
            continue
        seen_states.add(id(state))
        for attr in ("_states_to_forward_prefetch", "_states_to_backward_prefetch"):
            pref = getattr(state, attr, None)
            if isinstance(pref, list) and pref:
                kept_states = [
                    st for st in pref if len(_iter_fsdp_param_groups(st)) > 0
                ]
                if len(kept_states) != len(pref):
                    pruned += len(pref) - len(kept_states)
                    setattr(state, attr, kept_states)
    return pruned


def _coalesce_per_layer_fp32_groups(
    model: torch.nn.Module,
    *,
    small_fp32_group_max_bytes: int,
    max_layer_bytes: int = _MAX_COALESCED_FP32_GROUP_BYTES,
) -> tuple[int, int, int, int]:
    """Collapse multiple small FP32 child ``FSDPParamGroup``s within each decoder layer into one.

    Models with several FP32-protected submodules per decoder layer (e.g. Inkling-2's
    5-7 per-layer ``attention_input`` / ``mlp_input`` / ``mlp.gate`` / ``sconv``
    submodules -> ``320`` separate 32-rank FSDP2 groups across 48 layers) suffer
    ``320`` tiny cross-node ``AllGather`` + ``320`` ``ReduceScatter_f32`` barriers
    and bloated prefetch lists. Coalescing them onto their enclosing decoder layer's
    ``FSDPState._fsdp_param_groups`` reduces ``320 -> 48`` groups while strictly
    preserving:
      - 1 per-layer ``fsdp=32`` cross-ring resync point (no EP skew),
      - exact FP32 forward weights & exact FP32 ReduceScatter,
      - ``post_forward_mesh_info = None`` (0 backward FP32 AllGathers).

    Single-FP32-group layers (e.g. GLM-5's single ``mlp.gate`` per layer) are
    untouched (returns ``(0, 0, 0, 0)``).

    Returns ``(groups_coalesced_from, groups_coalesced_to, params_coalesced, prefetch_pruned)``.
    """
    blocks = _find_decoder_layer_blocks(model)
    if not blocks:
        return 0, 0, 0, 0

    total_from = 0
    total_to = 0
    total_params = 0

    for layer_mod in blocks:
        layer_state = layer_mod._get_fsdp_state()
        if getattr(layer_state, "_is_root", None) is not None:
            continue
        layer_groups = getattr(layer_state, "_fsdp_param_groups", None)
        if not isinstance(layer_groups, list):
            continue
        layer_modules = getattr(layer_state, "_modules", None)
        if not layer_modules or len(layer_modules) != 1:
            continue
        if any(
            getattr(g, "_reset_sharded_params", False) or hasattr(g, "_reduce_dtype")
            for g in layer_groups
        ):
            continue

        existing_layer_fp32: Any | None = None
        for lg in layer_groups:
            mp = getattr(lg, "mp_policy", None)
            if mp is not None and mp.param_dtype in (None, torch.float32):
                existing_layer_fp32 = lg
                break

        ref_fp32: Any | None = existing_layer_fp32
        ref_fp32_mp: Any | None = (
            getattr(existing_layer_fp32, "mp_policy", None)
            if existing_layer_fp32 is not None
            else None
        )
        layer_bytes = (
            _estimate_fsdp_group_unsharded_bytes(existing_layer_fp32)
            if existing_layer_fp32 is not None
            else 0
        )

        eligible_children: list[tuple[Any, Any, int]] = []
        seen_child_states: set[int] = {id(layer_state)}

        for submod in _iter_modules(layer_mod):
            if submod is layer_mod or not isinstance(submod, FSDPModule):
                continue
            child_state = submod._get_fsdp_state()
            if id(child_state) in seen_child_states:
                continue
            seen_child_states.add(id(child_state))
            if getattr(child_state, "_is_root", None) is not None:
                continue
            child_groups = getattr(child_state, "_fsdp_param_groups", None)
            if not isinstance(child_groups, list):
                continue
            for grp in child_groups:
                mp = getattr(grp, "mp_policy", None)
                if mp is None or mp.param_dtype not in (None, torch.float32):
                    continue
                gbytes = _estimate_fsdp_group_unsharded_bytes(grp)
                if not (0 < gbytes <= int(small_fp32_group_max_bytes)):
                    continue
                if ref_fp32 is None:
                    if getattr(grp, "_reset_sharded_params", False) or hasattr(
                        grp, "_reduce_dtype"
                    ):
                        continue
                    if not getattr(grp, "fsdp_params", None):
                        continue
                    ref_fp32 = grp
                elif not _groups_compatible_for_fp32_coalesce(ref_fp32, grp):
                    continue
                if ref_fp32_mp is None:
                    ref_fp32_mp = mp
                elif (
                    mp.param_dtype != ref_fp32_mp.param_dtype
                    or mp.reduce_dtype != ref_fp32_mp.reduce_dtype
                ):
                    continue
                if layer_bytes + gbytes > int(max_layer_bytes):
                    continue
                eligible_children.append((child_state, grp, gbytes))
                layer_bytes += gbytes

        layer_sources = len(eligible_children) + (1 if existing_layer_fp32 is not None else 0)
        if layer_sources < 2 or not eligible_children:
            continue

        if existing_layer_fp32 is not None:
            target_group = existing_layer_fp32
            sources_to_merge = eligible_children
        else:
            first_state, target_group, _ = eligible_children[0]
            first_state._fsdp_param_groups.remove(target_group)
            target_group.modules = layer_modules
            layer_groups.append(target_group)
            sources_to_merge = eligible_children[1:]

        for src_state, src_grp, _ in sources_to_merge:
            target_group.fsdp_params.extend(src_grp.fsdp_params)
            src_state._fsdp_param_groups.remove(src_grp)

        target_group.post_forward_mesh_info = None
        for fp in target_group.fsdp_params:
            fp.post_forward_mesh_info = None

        total_from += layer_sources
        total_to += 1
        total_params += len(target_group.fsdp_params)

    pruned = _prune_emptied_fsdp_prefetch_references(model) if total_to > 0 else 0
    return total_from, total_to, total_params, pruned


def _configure_fsdp2_forward_prefetch_blocks(
    model: torch.nn.Module,
    *,
    num_blocks: int,
) -> int:
    """Configure decoder-only ``num_blocks`` FSDP2 forward prefetch and strip cross-tower leaks.

    Acts for ``num_blocks >= 1`` on models whose decoder layers already
    participate in manual forward prefetch (``_fsdp_modules`` or existing
    ``_states_to_forward_prefetch``) so non-prefetched toy modules remain
    untouched. Filters out emptied coalesced FP32 submodules (0
    ``_fsdp_param_groups``) and clears stale VLM cross-tower links created by
    VeOmni's flat ``layer_pairs_list`` (e.g. ``language_model.layers[-1]``
    prefetching frozen ``vision_tower.layers[0]``).
    """
    n_prefetch = int(num_blocks)
    if n_prefetch < 1:
        return 0

    blocks = _find_decoder_layer_blocks(model)
    if len(blocks) < 3:
        return 0

    has_manual_prefetch = any(
        hasattr(b, "_fsdp_modules")
        or bool(getattr(b._get_fsdp_state(), "_states_to_forward_prefetch", None))
        for b in blocks
    )
    if not has_manual_prefetch:
        return 0

    decoder_state_ids: set[int] = set()
    for blk in blocks:
        decoder_state_ids.add(id(blk._get_fsdp_state()))
        for m in getattr(blk, "_fsdp_modules", ()):
            if isinstance(m, FSDPModule):
                decoder_state_ids.add(id(m._get_fsdp_state()))

    configured = 0
    for idx, cur_block in enumerate(blocks):
        setter = getattr(cur_block, "set_modules_to_forward_prefetch", None)
        prefetch_mods: list[FSDPModule] = []
        seen_ids: set[int] = set()
        for off in range(1, n_prefetch + 1):
            if idx + off >= len(blocks):
                break
            nb = blocks[idx + off]
            raw_mods = list(reversed(getattr(nb, "_fsdp_modules", (nb,))))
            for m in raw_mods:
                if (
                    isinstance(m, FSDPModule)
                    and id(m) not in seen_ids
                    and len(_iter_fsdp_param_groups(m._get_fsdp_state())) > 0
                ):
                    seen_ids.add(id(m))
                    prefetch_mods.append(m)
        if prefetch_mods:
            if callable(setter):
                setter(prefetch_mods)
                configured += 1
            else:
                cur_state = cur_block._get_fsdp_state()
                if hasattr(cur_state, "_states_to_forward_prefetch"):
                    cur_state._states_to_forward_prefetch = [
                        m._get_fsdp_state() for m in prefetch_mods
                    ]
                    configured += 1
        else:
            # Last decoder layer: explicitly clear any stale VeOmni cross-tower
            # forward prefetch (e.g. language_model.layers[-1] -> vision_tower.layers[0]).
            if callable(setter):
                setter([])
            cur_state = cur_block._get_fsdp_state()
            if hasattr(cur_state, "_states_to_forward_prefetch"):
                cur_state._states_to_forward_prefetch = []

    # Strip any cross-tower backward/forward prefetch references linking non-decoder
    # FSDP modules (e.g. frozen vision_tower.layers[0]) to decoder states, and vice versa.
    first_bwd_pref = getattr(blocks[0]._get_fsdp_state(), "_states_to_backward_prefetch", None)
    if isinstance(first_bwd_pref, list) and first_bwd_pref:
        blocks[0]._get_fsdp_state()._states_to_backward_prefetch = [
            st for st in first_bwd_pref if id(st) in decoder_state_ids
        ]
    seen_non_dec: set[int] = set()
    for submod in _iter_modules(model):
        if not isinstance(submod, FSDPModule):
            continue
        st = submod._get_fsdp_state()
        st_id = id(st)
        if st_id in decoder_state_ids or st_id in seen_non_dec:
            continue
        seen_non_dec.add(st_id)
        for attr in ("_states_to_forward_prefetch", "_states_to_backward_prefetch"):
            pref = getattr(st, attr, None)
            if isinstance(pref, list) and pref:
                kept = [s for s in pref if id(s) not in decoder_state_ids]
                if len(kept) != len(pref):
                    setattr(st, attr, kept)

    return configured


def _is_inkling2_model(model: Any) -> bool:
    """Return True when ``model`` is an Inkling-2 CausalLM/VLM instance (never GLM-5 or generic mock)."""
    if bool(getattr(model, "_inkling2_veomni_invariant_installed", False)):
        return True
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    if getattr(cfg, "model_type", None) in _INKLING2_MODEL_TYPES:
        return True
    text_cfg = getattr(cfg, "text_config", None)
    return getattr(text_cfg, "model_type", None) in _INKLING2_MODEL_TYPES


def _is_deepseek_v41_model(model: Any) -> bool:
    """Return True when ``model`` is a DeepSeek-V4.1 CausalLM/VLM instance."""
    if bool(getattr(model, "_deepseek_v41_veomni_invariant_installed", False)) or bool(
        getattr(model, "_deepseek_v41_invariant_installed", False)
    ):
        return True
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    if getattr(cfg, "model_type", None) in _DEEPSEEK_V41_MODEL_TYPES:
        return True
    text_cfg = getattr(cfg, "text_config", None)
    return getattr(text_cfg, "model_type", None) in _DEEPSEEK_V41_MODEL_TYPES


def _estimate_fsdp_group_unsharded_compute_bytes(group: Any) -> int:
    """Estimate GPU unsharded bytes of ``group`` at its active ``mp_policy.param_dtype``."""
    mp = getattr(group, "mp_policy", None)
    param_dtype = getattr(mp, "param_dtype", None) if mp is not None else None
    total = 0
    ws = int(getattr(getattr(group, "mesh_info", None), "shard_mesh_size", 1) or 1)
    for fp in getattr(group, "fsdp_params", ()) or ():
        orig_size = getattr(fp, "_orig_size", None)
        sp = getattr(fp, "sharded_param", None)
        if param_dtype is not None:
            elem_size = int(torch.empty((), dtype=param_dtype).element_size())
        elif isinstance(sp, torch.Tensor):
            elem_size = int(sp.element_size())
        else:
            elem_size = 4
        if orig_size is not None:
            total += int(orig_size.numel()) * elem_size
        elif isinstance(sp, torch.Tensor):
            total += int(sp.numel()) * ws * elem_size
    return total


_DEEPSEEK_V41_SMALL_FP32_GROUP_MAX_BYTES: int = 4 * 1024 * 1024


def _group_contains_fp8_expert_param(group: Any) -> bool:
    for fp in getattr(group, "fsdp_params", ()) or ():
        if getattr(fp, "_glm5_fp8_ag_hook", None) is not None:
            return True
        mod_info = getattr(fp, "_module_info", None)
        if mod_info is not None:
            pname = str(getattr(mod_info, "param_name", ""))
            if pname in _EXPERT_PARAM_NAMES:
                return True
            mod = getattr(mod_info, "module", None)
            if mod is not None and _is_glm5_fp8_expert_module("", mod):
                return True
    return False


def _keep_inkling2_dense_layers_unsharded_after_forward(
    model: torch.nn.Module,
    *,
    max_total_bytes: int | None = None,
    max_layer_bytes: int | None = None,
    total_memory_bytes: int | None = None,
) -> int:
    """Keep compact dense BF16 decoder groups unsharded across forward -> backward via prefix-greedy budgeting.

    Retains the largest prefix of eligible dense BF16 decoder groups whose
    individual layer footprint is ``<= layer_cap_bytes`` and cumulative footprint
    fits within ``budget_bytes = min(max_total_bytes, max(256 MiB, 8% HBM))``
    (while keeping ``reshard_after_backward=True`` so every layer frees its
    unsharded weights during backward). Unlike an all-or-nothing abort, prefix-greedy
    retention avoids silently dropping all 40-48 layers to 0 on 141 GiB H200 or
    wider layers, and emits structured degradation telemetry whenever any eligible
    layer is skipped.
    """
    blocks = _find_decoder_layer_blocks(model)
    if not blocks:
        return 0

    candidates: list[tuple[Any, int]] = []
    seen_groups: set[int] = set()
    dev_sample: torch.device | None = None

    for layer_mod in blocks:
        state = layer_mod._get_fsdp_state()
        for group in _iter_fsdp_param_groups(state):
            gid = id(group)
            if gid in seen_groups:
                continue
            seen_groups.add(gid)
            mp = getattr(group, "mp_policy", None)
            if mp is None or mp.param_dtype != torch.bfloat16:
                continue
            if getattr(group, "post_forward_mesh_info", None) is None:
                continue
            if not bool(getattr(group, "reshard_after_backward", True)):
                continue
            if getattr(group, "_reset_sharded_params", False):
                continue
            if _group_contains_fp8_expert_param(group):
                continue
            gbytes = _estimate_fsdp_group_unsharded_compute_bytes(group)
            if gbytes <= 0:
                continue
            if dev_sample is None:
                gdev = getattr(group, "device", None)
                if isinstance(gdev, torch.device) and gdev.type == "cuda":
                    dev_sample = gdev
            candidates.append((group, gbytes))

    if not candidates:
        return 0

    total_hbm = total_memory_bytes
    if total_hbm is None and dev_sample is not None and torch.cuda.is_available():
        try:
            total_hbm = int(torch.cuda.get_device_properties(dev_sample).total_memory)
        except Exception:
            total_hbm = None

    budget_bytes = (
        _DEFAULT_DENSE_UNSHARDED_MAX_BYTES
        if max_total_bytes is None
        else max(0, int(max_total_bytes))
    )
    if total_hbm is not None and int(total_hbm) > 0:
        hbm_cap = max(256 * 1024 * 1024, (int(total_hbm) * 8) // 100)
        budget_bytes = min(budget_bytes, hbm_cap)

    if max_layer_bytes is not None:
        layer_cap_bytes = max(0, int(max_layer_bytes))
    elif total_hbm is not None and int(total_hbm) > 0:
        # 0.5% HBM floor-clamped at 640 MiB (~892 MiB on 178 GiB B200, ~705 MiB on 141 GiB H200).
        layer_cap_bytes = max(_MAX_DENSE_LAYER_BYTES, (int(total_hbm) * 5) // 1000)
    else:
        layer_cap_bytes = _MAX_DENSE_LAYER_BYTES

    kept = 0
    kept_bytes = 0
    skipped_oversize = 0
    skipped_budget = 0
    for group, gbytes in candidates:
        if gbytes > layer_cap_bytes:
            skipped_oversize += 1
            continue
        if kept_bytes + gbytes > budget_bytes:
            skipped_budget += 1
            continue
        group.post_forward_mesh_info = None
        for fp in getattr(group, "fsdp_params", ()) or ():
            fp.post_forward_mesh_info = None
        kept += 1
        kept_bytes += gbytes

    if skipped_oversize > 0 or skipped_budget > 0:
        record_degradation(
            "fsdp",
            "dense_unsharded_partial_or_dropped",
            (
                f"FSDP2 prefix-greedy dense-unsharded kept {kept}/{len(candidates)} layers "
                f"({kept_bytes / (1024**3):.2f} / {budget_bytes / (1024**3):.2f} GiB budget; "
                f"skipped_oversize={skipped_oversize} [cap={layer_cap_bytes / (1024**2):.0f} MiB], "
                f"skipped_budget={skipped_budget})."
            ),
            bucket="dense_unsharded",
            severity="warning",
            kept_layers=int(kept),
            total_layers=len(candidates),
            kept_bytes=int(kept_bytes),
            budget_bytes=int(budget_bytes),
            layer_cap_bytes=int(layer_cap_bytes),
            skipped_oversize=int(skipped_oversize),
            skipped_budget=int(skipped_budget),
        )
    return kept


def configure_glm5_fsdp2_comm_overlap(
    model: torch.nn.Module,
    *,
    separate_reduce_scatter_group: bool = False,
    reduce_scatter_max_input_buffers: int | None = 3,
    bf16_reduce_scatter: bool = True,
    bf16_reduce_scatter_fp32_groups: bool = False,
    keep_small_fp32_groups_unsharded_after_forward: bool = True,
    small_fp32_group_max_bytes: int = 32 * 1024 * 1024,
    coalesce_small_fp32_groups: bool = False,
    forward_prefetch_blocks: int = 1,
    coalesce_per_layer_fp32_groups: bool = True,
    keep_dense_unsharded_after_forward: bool | None = None,
) -> dict[str, int]:
    """Configure PyTorch 2.13 FSDP2 comm overlap and BF16 ReduceScatter across all GLM-5 groups.

    - ``separate_reduce_scatter_group=False`` (default) keeps AllGather and
      ReduceScatter on one shared NCCL communicator so concurrent dual-comm
      rank skew never stalls ReduceScatter (observed ~2-16x ReduceScatter
      regression when enabled under CPU offload or tight backward overlap).
      Callers may still opt in with ``separate_reduce_scatter_group=True``.
    - ``reduce_scatter_max_input_buffers=3`` (default) allows all 3 ReduceScatter
      groups per MoE layer (``experts``, ``mlp.gate``, ``ordinary``) to remain in
      flight concurrently without forcing compute-stream eviction stalls.
    - ``coalesce_small_fp32_groups=False`` (default) preserves per-layer
      ``fsdp=32`` cross-ring resync points between independent ``ep_fsdp=4``
      rings on GLM-5.3 (preventing +488ms EP P2P skew and +340ms AG contention
      measured on 32xB200). On Inkling-2 and DeepSeek-V4.1 (where every decoder
      layer already has its own ``fsdp=32`` BF16 dense group and multiple FP32
      leaves — 320 on Inkling-2, 120 on DeepSeek-V4.1), automatically coalesces
      all small FP32 leaves into 1 root FP32 group (cutting 49/120 -> 1
      ``ReduceScatter_f32`` barriers at exact FP32 precision) and keeps compact
      dense BF16 decoder groups (``<= 640 MiB/layer``, total ``<= 14 GiB``,
      capped at ``8%`` of device HBM) unsharded after forward
      (``reshard_after_backward=True``).
    - ``forward_prefetch_blocks=1`` (default) retains 1-block VeOmni forward
      prefetch to avoid 2-block AG ring contention and save ~2 GiB HBM; pass
      ``>= 2`` to opt into multi-block prefetch.
    - ``bf16_reduce_scatter=True`` sets ``reduce_dtype=torch.bfloat16`` on BF16
      mixed-precision FSDP2 groups (all routed experts and ordinary dense layers,
      ``99.73%`` of model bytes). ``bf16_reduce_scatter_fp32_groups=False``
      (default) preserves full 23-bit FP32 ReduceScatter on FP32-forward groups
      (``param_dtype=None`` / ``float32``, i.e., ``mlp.gate.weight``,
      ``indexer.weights_proj``, and FP32 norms) so sensitive router/indexer/norm
      gradients avoid 32-rank BF16 swamping under ragged RL batches (consistent
      with their FP32 optimizer states). Callers may still opt in with
      ``bf16_reduce_scatter_fp32_groups=True`` (keeping ``param_dtype`` untouched
      for 0-ULP FP32 forward weights).
    - ``keep_small_fp32_groups_unsharded_after_forward=True`` (default) keeps any
      remaining small FP32-only groups (``<= small_fp32_group_max_bytes``)
      unsharded between forward and backward (``post_forward_mesh_info = None``),
      eliminating redundant backward AllGather collectives while keeping
      ``reshard_after_backward=True`` for CPU-offloaded AdamW.
      Must be called before the first forward/lazy_init.
    """
    summary = {
        "fsdp_modules": 0,
        "separate_rs_enabled": 0,
        "rs_max_input_buffers_set": 0,
        "bf16_rs_groups": 0,
        "bf16_rs_fp32_groups": 0,
        "fp32_groups_kept_unsharded_after_forward": 0,
        "fp32_groups_kept_unsharded_bytes": 0,
        "dense_groups_kept_unsharded_after_forward": 0,
        "fp32_groups_coalesced_from": 0,
        "fp32_groups_coalesced_to": 0,
        "fp32_params_coalesced": 0,
        "fp32_prefetch_pruned": 0,
        "forward_prefetch_blocks_configured": 0,
    }
    try:
        from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
            install_fsdp2_coalesced_offload_ag_patch,
        )

        install_fsdp2_coalesced_offload_ag_patch()
    except Exception:
        pass
    try:
        _install_fsdp_multi_input_shard_copy_out_patch()
    except Exception:
        pass

    is_inkling2 = _is_inkling2_model(model)
    is_deepseek_v41 = _is_deepseek_v41_model(model)
    is_compact_multi_fp32_model = is_inkling2 or is_deepseek_v41
    # DeepSeek-V4.1 rejects auto small-FP32 root coalescing (+595 ms tail RS + 4x 11.8 GiB
    # retries; requires explicit coalesce_small_fp32_groups=True) while keeping dense-unsharded
    # defaults intact via is_compact_multi_fp32_model.
    effective_coalesce_root_fp32 = bool(coalesce_small_fp32_groups) or (
        bool(coalesce_per_layer_fp32_groups) and is_inkling2
    )
    if effective_coalesce_root_fp32:
        c_from, c_to, c_params = _coalesce_small_fp32_groups_to_root(
            model,
            small_fp32_group_max_bytes=int(small_fp32_group_max_bytes),
        )
        summary["fp32_groups_coalesced_from"] = c_from
        summary["fp32_groups_coalesced_to"] = c_to
        summary["fp32_params_coalesced"] = c_params
        if c_to > 0:
            summary["fp32_groups_kept_unsharded_after_forward"] += c_to
            summary["fp32_prefetch_pruned"] = _prune_emptied_fsdp_prefetch_references(model)
    elif coalesce_per_layer_fp32_groups and not is_deepseek_v41:
        c_from, c_to, c_params, c_pruned = _coalesce_per_layer_fp32_groups(
            model,
            small_fp32_group_max_bytes=int(small_fp32_group_max_bytes),
        )
        summary["fp32_groups_coalesced_from"] = c_from
        summary["fp32_groups_coalesced_to"] = c_to
        summary["fp32_params_coalesced"] = c_params
        summary["fp32_prefetch_pruned"] = c_pruned
        if c_to > 0:
            summary["fp32_groups_kept_unsharded_after_forward"] += c_to

    effective_keep_dense = (
        is_compact_multi_fp32_model
        if keep_dense_unsharded_after_forward is None
        else bool(keep_dense_unsharded_after_forward)
    )
    if effective_keep_dense:
        summary["dense_groups_kept_unsharded_after_forward"] = (
            _keep_inkling2_dense_layers_unsharded_after_forward(model)
        )

    if separate_reduce_scatter_group:
        if isinstance(model, FSDPModule) and callable(
            getattr(model, "set_separate_reduce_scatter_group", None)
        ):
            model.set_separate_reduce_scatter_group(True)
            summary["separate_rs_enabled"] = 1
        else:
            new_groups: dict[Any, Any] = {}
            for submod in _iter_modules(model):
                if not isinstance(submod, FSDPModule):
                    continue
                state = submod._get_fsdp_state()
                for group in _iter_fsdp_param_groups(state):
                    setter = getattr(group, "_set_separate_reduce_scatter_group", None)
                    if callable(setter):
                        setter(True, new_groups)
                        summary["separate_rs_enabled"] = 1

    for submod in _iter_modules(model):
        if not isinstance(submod, FSDPModule):
            continue
        summary["fsdp_modules"] += 1
        if reduce_scatter_max_input_buffers is not None:
            buf_setter = getattr(submod, "set_reduce_scatter_max_input_buffers", None)
            if callable(buf_setter):
                buf_setter(max(1, int(reduce_scatter_max_input_buffers)), recurse=False)
                summary["rs_max_input_buffers_set"] += 1
        state = submod._get_fsdp_state()
        for group in _iter_fsdp_param_groups(state):
            mp = getattr(group, "mp_policy", None)
            is_bf16_group = mp is not None and mp.param_dtype == torch.bfloat16
            is_fp32_group = mp is not None and mp.param_dtype in (None, torch.float32)

            if bf16_reduce_scatter and (
                is_bf16_group or (bf16_reduce_scatter_fp32_groups and is_fp32_group)
            ):
                if group._reset_sharded_params or hasattr(group, "_reduce_dtype"):
                    raise ValueError(
                        "configure_glm5_fsdp2_comm_overlap(bf16_reduce_scatter=True) "
                        "must be called before FSDP2's first forward/lazy_init."
                    )
                from dataclasses import replace as dc_replace

                # Preserve mp.param_dtype untouched (None/float32 for 0-ULP FP32 forward)!
                new_mp = dc_replace(mp, reduce_dtype=torch.bfloat16)
                group.mp_policy = new_mp
                for fp in group.fsdp_params:
                    fp.mp_policy = new_mp
                    fp.init_dtype_attrs(new_mp)
                summary["bf16_rs_groups"] += 1
                if is_fp32_group:
                    summary["bf16_rs_fp32_groups"] += 1

            if (
                keep_small_fp32_groups_unsharded_after_forward
                and is_fp32_group
                and getattr(group, "post_forward_mesh_info", None) is not None
            ):
                eff_small_fp32_cap = int(small_fp32_group_max_bytes)
                if is_deepseek_v41 and eff_small_fp32_cap == 32 * 1024 * 1024:
                    eff_small_fp32_cap = _DEEPSEEK_V41_SMALL_FP32_GROUP_MAX_BYTES
                group_bytes = _estimate_fsdp_group_unsharded_bytes(group)
                if 0 < group_bytes <= eff_small_fp32_cap:
                    group.post_forward_mesh_info = None
                    for fp in getattr(group, "fsdp_params", ()) or ():
                        if hasattr(fp, "post_forward_mesh_info"):
                            fp.post_forward_mesh_info = None
                    summary["fp32_groups_kept_unsharded_after_forward"] += 1
                    summary["fp32_groups_kept_unsharded_bytes"] += int(group_bytes)

    if int(forward_prefetch_blocks) >= 1:
        summary["forward_prefetch_blocks_configured"] = _configure_fsdp2_forward_prefetch_blocks(
            model,
            num_blocks=int(forward_prefetch_blocks),
        )

    return summary


__all__ = [
    "Glm5Fp8Weight",
    "alloc_packed_scale_buffer",
    "bf16_grad_d2h_stats",
    "collect_fp32_optimizer_state_param_ids",
    "configure_glm5_fsdp2_comm_overlap",
    "demote_offloaded_expert_master_to_pageable_thp",
    "drain_bf16_grad_d2h",
    "ensure_demoted_offloaded_experts_pageable",
    "estimate_fp8_gpu_l2_planned_slab_bytes",
    "expand_tile_words_to_packed_scale",
    "extract_fp8_weight_for_deepgemm",
    "extract_packed_tile_words",
    "glm5_fp8_cache_stats",
    "hook_optimizer_fp8_cache_invalidation",
    "install_fsdp2_bf16_grad_d2h_patch",
    "invalidate_glm5_fp8_weight_cache",
    "mark_persistent_bf16_grad_buf_free",
    "prefill_glm5_cpu_fp8_weight_cache",
    "register_glm5_fp8_all_gather",
    "release_bf16_grad_d2h_buffers",
    "release_glm5_fp8_weight_cache",
    "release_persistent_bf16_grad_buffers",
    "unpack_tile_words_to_fp32",
]
