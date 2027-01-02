# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Topology-invariant hybrid tensor-parallel row-parallel linear (K-tree).

Computes ``Y = sum_l (X_l @ W_l^T)`` over ``num_leaves in {2, 4, 8}`` canonical
K-slices using a fixed BF16 binary reduction tree:

    node(left, right) = (left.to(float32) + right.to(float32)).to(bfloat16)

On SM100 each leaf executes through :mod:`.sm100_core` (0-ULP bitwise
identical to ``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")``). Every rank
``r in [0, tp_size)`` owns ``leaves_per_rank = num_leaves // tp_size``
contiguous leaves, reduces its local subtree in canonical binary order, and
reduces the ``tp_size`` rank partials across NVLink P2P via
:mod:`invariant_kernel.kernels.common.dist_p2p` (falling back to
bounded-memory chunked ``dist.all_gather_single`` when NVLink P2P symmetric
memory is unavailable).

Because the tree topology and every BF16 rounding boundary depend solely on
``num_leaves`` (not ``tp_size``), ``TP=1 == TP=2 == TP=4 == TP=8`` to exact
0-ULP (``diff_bits == 0``) with zero ``tbik_nvshmem`` C++ build dependency.

SM90 supports TP=1/2/4/8 with fixed Triton matmul and bounded NCCL collectives.
For TP4/8 with M >= 1024 and default chunking, each rank reduces disjoint
stripes in canonical rank order before gathering final BF16 values.
Parity is within one architecture at a fixed leaf count.

Communication memory stays bounded across token counts:
- NVLink P2P primary path: reusable 3-slot symmetric staging buffer via
  :class:`..dist_p2p.SymmSlotRing` capped at ``<= 40 MiB`` per rank (2 ping-pong
  slots for 1-barrier eager execution + 1 dedicated 2-barrier slot for race-free
  CUDA Graph capture/replay), chunking ``M > chunk_rows`` across
  ``chunk_rows <= 1024`` rows.
- NCCL path: unchunked ``all_gather`` for ``M <= 256``. For larger inputs the
  default chunk size targets 20 MiB per rank. Explicit ``chunk_rows`` overrides it.
"""

from __future__ import annotations

from collections.abc import Callable
from .deep_gemm_loader import make_deep_gemm_loader
from typing import Any

import torch
import torch.distributed as dist

from ..arch import is_sm90, is_sm100
from .fixed_matmul import _fixed_matmul
from ..dist_p2p import (
    DEFAULT_MAX_CHUNK_ROWS,
    DEFAULT_MAX_COMM_BYTES,
    DEFAULT_SYMM_MAX_BYTES,
    SMALL_M_THRESHOLD,
    SYMM_NUM_SLOTS,
    SYMM_SIG_BYTES,
    SYMM_SLOT_ALIGN_BYTES,
    SymmP2PPool,
    SymmSlotRing,
    align_up,
    bounded_all_gather_fallback,
    canonical_bf16_tree_reduce,
    compute_bounded_comm_chunk_rows,
    compute_symm_chunk_rows,
    launch_tree_reduce as _launch_tree_reduce,
    p2p_allreduce_into,
    p2p_reduce_slot_into,
)
from .sm100_core import run_sm100_spec_into


SUPPORTED_NUM_LEAVES: tuple[int, ...] = (2, 4, 8)
SUPPORTED_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_MAX_LEAF_BYTES: int = 40 * 1024 * 1024  # 40 MiB floor for local leaf scratch
_MAX_AUTO_LEAF_BYTES: int = 576 * 1024 * 1024  # 576 MiB HBM-derived cap (matches 8192-row BF16 tree)


def effective_max_leaf_bytes(
    device: torch.device | None = None,
    *,
    total_memory_bytes: int | None = None,
) -> int:
    """Derive local leaf scratch byte ceiling from device HBM (zero env knobs).

    Scales at ``total_hbm // 256`` (~0.39% HBM), clamped to
    ``[DEFAULT_MAX_LEAF_BYTES, 576 MiB]``: ``576 MiB`` on 178 GiB B200 / 141 GiB
    H200 (giving GLM-5.3 ``N=6144`` 6,144 rows/chunk and DeepSeek-V4.1 ``N=5120``
    7,168 rows/chunk instead of 256-512 row GEMM fragmentation) and ``320 MiB``
    on 80 GiB H100.
    """
    hbm = total_memory_bytes
    if hbm is None:
        if device is None or device.type != "cuda" or not torch.cuda.is_available():
            return DEFAULT_MAX_LEAF_BYTES
        try:
            hbm = int(torch.cuda.get_device_properties(device).total_memory)
        except Exception:
            return DEFAULT_MAX_LEAF_BYTES
    if int(hbm) <= 0:
        return DEFAULT_MAX_LEAF_BYTES
    return min(_MAX_AUTO_LEAF_BYTES, max(DEFAULT_MAX_LEAF_BYTES, int(hbm) // 256))


def compute_local_leaf_chunk_rows(
    m: int,
    n: int,
    leaves_per_rank: int,
    device: torch.device | None = None,
    *,
    total_memory_bytes: int | None = None,
) -> int:
    """Compute bounded ``M`` chunk size for local binary-tree leaf GEMMs."""
    if leaves_per_rank <= 1 or m <= 0:
        return max(0, int(m))
    max_leaf_bytes = effective_max_leaf_bytes(device, total_memory_bytes=total_memory_bytes)
    leaf_row_bytes = max(1, int(leaves_per_rank) * int(n) * 2)
    max_leaf_rows = max(1, max_leaf_bytes // leaf_row_bytes)
    if m <= max_leaf_rows:
        return int(m)
    gemm_chunk_rows = max(256, (max_leaf_rows // 256) * 256)
    return min(int(m), gemm_chunk_rows)

_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)


_default_load_deep_gemm = make_deep_gemm_loader(
    required_version=None,
    consumer_label="tp_tree SM100 linear",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=True,
    track_sys_modules=False,
)


def resolve_tp_tree_geometry(
    k_local: int,
    *,
    num_leaves: int = 8,
    tp_size: int | None = None,
    group: Any = None,
) -> tuple[int, int, int]:
    """Validate and return ``(tp_size, leaves_per_rank, k_leaf)``."""
    if num_leaves not in SUPPORTED_NUM_LEAVES:
        raise ValueError(f"num_leaves must be in {SUPPORTED_NUM_LEAVES}, got {num_leaves}")

    if group is not None:
        world_size = int(dist.get_world_size(group))
        if tp_size is not None and tp_size != world_size:
            raise ValueError(f"tp_size={tp_size} does not match group world_size={world_size}")
        resolved_tp = world_size
    elif tp_size is not None:
        resolved_tp = int(tp_size)
    elif dist.is_available() and dist.is_initialized():
        resolved_tp = int(dist.get_world_size())
    else:
        resolved_tp = 1

    if resolved_tp not in SUPPORTED_TP_SIZES:
        raise ValueError(f"tp_size must be in {SUPPORTED_TP_SIZES}, got {resolved_tp}")
    if num_leaves % resolved_tp != 0:
        raise ValueError(
            f"num_leaves={num_leaves} must be divisible by tp_size={resolved_tp}"
        )

    leaves_per_rank = num_leaves // resolved_tp
    if k_local <= 0 or k_local % leaves_per_rank != 0:
        raise ValueError(
            f"k_local={k_local} must be positive and divisible by leaves_per_rank={leaves_per_rank}"
        )
    k_leaf = k_local // leaves_per_rank
    if k_leaf % 16 != 0:
        raise ValueError(f"k_leaf={k_leaf} must be a multiple of 16 for SM100 UMMA/TMA alignment")
    return resolved_tp, leaves_per_rank, k_leaf


# ---------------------------------------------------------------------------
# Reusable Local Scratch & Shared SymmP2PPool / SymmSlotRing Lookup
# ---------------------------------------------------------------------------

_LOCAL_LEAF_SCRATCH: dict[int, torch.Tensor] = {}
_TP_RING_CACHE: dict[int, SymmSlotRing] = {}


def _ensure_cuda_device(device: torch.device) -> None:
    dev_idx = 0 if device.index is None else int(device.index)
    if torch.cuda.current_device() != dev_idx:
        torch.cuda.set_device(dev_idx)


def _get_local_leaf_scratch(
    device: torch.device,
    needed_elems: int,
) -> torch.Tensor:
    """Return a reusable flat BF16 leaf scratch tensor (grown lazily up to HBM-derived cap)."""
    dev_idx = 0 if device.index is None else int(device.index)
    buf = _LOCAL_LEAF_SCRATCH.get(dev_idx)
    if buf is not None and buf.numel() >= needed_elems:
        return buf[:needed_elems]
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((needed_elems,), dtype=torch.bfloat16, device=device)
    max_elems = effective_max_leaf_bytes(device) // 2
    alloc_elems = max(needed_elems, min(max_elems, max(needed_elems, 1024 * 2560 * 4)))
    buf = torch.empty((alloc_elems,), dtype=torch.bfloat16, device=device)
    _LOCAL_LEAF_SCRATCH[dev_idx] = buf
    return buf[:needed_elems]


def _get_tp_symm_ring(
    group: Any,
    device: torch.device,
    tp_size: int,
    needed_slot_elems: int,
) -> SymmSlotRing | None:
    """Return a reusable 3-slot NVLink P2P ring for TP reduction, or ``None`` if unavailable."""
    base_slot_bytes = align_up(needed_slot_elems * 2, SYMM_SLOT_ALIGN_BYTES)
    payload_budget = max(0, DEFAULT_SYMM_MAX_BYTES - SYMM_SIG_BYTES)
    max_slot_bytes = (
        payload_budget // (SYMM_NUM_SLOTS * SYMM_SLOT_ALIGN_BYTES)
    ) * SYMM_SLOT_ALIGN_BYTES
    # Allocate full max_slot_bytes (13.33 MiB/slot, still strictly <= 40 MiB total) when
    # base_slot_bytes reaches prefill scale so 3-slot pipelined RS+AG uses maximal tile width
    # (5 tiles at M=16K instead of 7) without mid-run SymmetricMemory pool reallocation.
    if base_slot_bytes * 2 >= max_slot_bytes // 2:
        slot_bytes = max_slot_bytes
    else:
        slot_bytes = min(
            max_slot_bytes,
            align_up(max(base_slot_bytes, base_slot_bytes * 2 + SYMM_SLOT_ALIGN_BYTES * tp_size), SYMM_SLOT_ALIGN_BYTES),
        )
    if slot_bytes < base_slot_bytes:
        slot_bytes = base_slot_bytes
    total_bytes = SYMM_NUM_SLOTS * slot_bytes + SYMM_SIG_BYTES
    pool = SymmP2PPool.get_or_create(
        group,
        device,
        total_bytes,
        expected_world_size=tp_size,
        tag="tp_tree",
        max_bytes=DEFAULT_SYMM_MAX_BYTES,
    )
    if pool is None:
        return None
    ring = _TP_RING_CACHE.get(id(pool))
    if ring is None or ring.pool is not pool:
        ring = SymmSlotRing(
            pool,
            slot_bytes=slot_bytes,
            sig_bytes=SYMM_SIG_BYTES,
            num_slots=SYMM_NUM_SLOTS,
            max_bytes=DEFAULT_SYMM_MAX_BYTES,
        )
        _TP_RING_CACHE[id(pool)] = ring
        return ring
    if ring.slot_bytes < slot_bytes or ring._generation != pool.generation:
        if not ring.ensure_layout(slot_bytes, sig_bytes=SYMM_SIG_BYTES):
            return None
    return ring


def _select_leaf_sm100_spec(m: int, n: int, k_leaf: int) -> str:
    """Select an optimal 0-ULP SM100 linear spec from ``sm100_core`` for a leaf."""
    if n % 8 != 0 or k_leaf % 16 != 0:
        return "deep_gemm"
    if m <= 16:
        if n >= 64 and k_leaf % 128 == 0:
            return "L_64x16_s11_t2_wFirst_xLast"
        if n >= 64 and k_leaf % 64 == 0:
            return "L_sw_64x16_c11_k64_t4"
        return "deep_gemm"
    if m <= 64:
        if n >= 64 and k_leaf % 128 == 0:
            return "L_64x32_c11_xLast_wFirst"
        return "deep_gemm"
    if m <= 256:
        if n >= 128 and k_leaf % 128 == 0:
            return "L_sw_128x96_c21_wFirst_xLast"
        return "deep_gemm"
    if m <= 1024:
        if n >= 256 and k_leaf % 64 == 0:
            return "Q_256x160_k64_c21_np_wLast"
        return "deep_gemm"
    if m <= 4096:
        if n >= 160 and k_leaf % 64 == 0:
            return "Q_sw_256x160_c21_clc_wLast"
        return "deep_gemm"
    if n >= 256 and k_leaf % 64 == 0:
        return "Q_256x256_c21_clc_z1M_s6e2_wLast"
    return "deep_gemm"


def _validate_local_inputs(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    output: torch.Tensor | None,
) -> tuple[int, int, int]:
    if x_local.ndim != 2 or w_local.ndim != 2:
        raise RuntimeError(
            f"tp_row_parallel_linear requires 2D tensors, got {tuple(x_local.shape)} and {tuple(w_local.shape)}"
        )
    if x_local.dtype is not torch.bfloat16 or w_local.dtype is not torch.bfloat16:
        raise RuntimeError("tp_row_parallel_linear requires BF16 tensors")
    m, k_local = map(int, x_local.shape)
    n, w_k = map(int, w_local.shape)
    if k_local != w_k:
        raise RuntimeError(f"tp_row_parallel_linear K dimensions differ ({k_local} vs {w_k})")
    if n <= 0 or n % 8 != 0:
        raise RuntimeError(f"tp_row_parallel_linear requires N > 0 and N % 8 == 0, got N={n}")
    if not x_local.is_cuda or x_local.device != w_local.device:
        raise RuntimeError("tp_row_parallel_linear requires tensors on one CUDA device")
    if not (is_sm100(x_local.device) or is_sm90(x_local.device)):
        raise RuntimeError("tp_row_parallel_linear requires SM90 or SM100")

    def _aligned_row_major(t: torch.Tensor) -> bool:
        return (
            t.stride(1) == 1
            and t.data_ptr() % 16 == 0
            and (t.shape[0] <= 1 or (t.stride(0) * t.element_size()) % 16 == 0)
        )

    if not _aligned_row_major(x_local) or not _aligned_row_major(w_local):
        raise RuntimeError("tp_row_parallel_linear requires 16-byte aligned row-major inputs")

    if output is not None:
        if (
            tuple(output.shape) != (m, n)
            or output.dtype is not torch.bfloat16
            or output.device != x_local.device
            or not output.is_contiguous()
        ):
            raise RuntimeError(
                f"tp_row_parallel_linear output must be contiguous BF16 {(m, n)}"
            )
    return m, n, k_local


def _run_local_forward_unchecked(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    output: torch.Tensor,
    *,
    m: int,
    n: int,
    leaves_per_rank: int,
    k_leaf: int,
    dg_loader: Callable[[], Any],
) -> None:
    sm100 = is_sm100(x_local.device)
    if leaves_per_rank == 1:
        if not sm100:
            _fixed_matmul(x_local, w_local, output_dtype=torch.bfloat16, output=output, sm90_tp=True)
            return
        spec = _select_leaf_sm100_spec(m, n, k_leaf)
        run_sm100_spec_into(
            x_local,
            w_local,
            output,
            spec=spec,
            load_deep_gemm_fn=dg_loader,
        )
        return

    # For up to two 16-row tiles, avoid staging both leaves and launching a separate reduction.
    if not sm100 and leaves_per_rank == 2 and m <= 32 and k_leaf % 64 == 0:
        _fixed_matmul(x_local, w_local, output_dtype=torch.bfloat16, output=output, sm90_pair=True)
        return

    gemm_chunk_rows = compute_local_leaf_chunk_rows(
        m, n, leaves_per_rank, x_local.device
    )

    needed_elems = leaves_per_rank * gemm_chunk_rows * n
    # Keep SM90 scratch private to the caller's stream and graph memory pool.
    leaves_flat = (
        _get_local_leaf_scratch(x_local.device, needed_elems)
        if sm100 else x_local.new_empty((needed_elems,))
    )
    leaves_buf = leaves_flat.view(leaves_per_rank, gemm_chunk_rows, n)
    w_slices = [w_local[:, l * k_leaf : (l + 1) * k_leaf] for l in range(leaves_per_rank)]

    for r0 in range(0, m, gemm_chunk_rows):
        r1 = min(m, r0 + gemm_chunk_rows)
        chunk_m = r1 - r0
        if sm100:
            spec = _select_leaf_sm100_spec(chunk_m, n, k_leaf)
        if chunk_m == gemm_chunk_rows:
            chunk_leaves = leaves_buf
        else:
            chunk_leaves = leaves_flat[: leaves_per_rank * chunk_m * n].view(
                leaves_per_rank, chunk_m, n
            )
        for l in range(leaves_per_rank):
            x_slice = x_local[r0:r1, l * k_leaf : (l + 1) * k_leaf]
            if not sm100:
                _fixed_matmul(
                    x_slice, w_slices[l], output_dtype=torch.bfloat16, output=chunk_leaves[l], sm90_tp=True
                )
                continue
            run_sm100_spec_into(
                x_slice,
                w_slices[l],
                chunk_leaves[l],
                spec=spec,
                load_deep_gemm_fn=dg_loader,
            )
        _launch_tree_reduce(chunk_leaves, output[r0:r1])


def tp_row_parallel_linear_local_forward(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    *,
    num_leaves: int = 8,
    tp_size: int = 1,
    output: torch.Tensor | None = None,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> torch.Tensor:
    """Compute a single rank's canonical binary-tree partial sum ``[M, N]`` in BF16.

    When ``leaves_per_rank == 1``, computes one GEMM directly into ``output``.
    When ``leaves_per_rank > 1``, computes each K-leaf with the architecture's GEMM
    and reduces the local leaves in canonical binary-tree order, chunking along ``M``
    when leaf scratch would exceed the HBM-derived :func:`effective_max_leaf_bytes`
    budget (falling back to :data:`DEFAULT_MAX_LEAF_BYTES` when total HBM is unavailable).
    """
    m, n, k_local = _validate_local_inputs(x_local, w_local, output)
    _, leaves_per_rank, k_leaf = resolve_tp_tree_geometry(
        k_local,
        num_leaves=num_leaves,
        tp_size=tp_size,
    )
    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("tp_row_parallel_linear output must be preallocated during graph capture")
        output = torch.empty((m, n), dtype=torch.bfloat16, device=x_local.device)
    if m == 0:
        return output

    dg_loader = _default_load_deep_gemm if load_deep_gemm_fn is None else load_deep_gemm_fn
    _ensure_cuda_device(x_local.device)
    _run_local_forward_unchecked(
        x_local,
        w_local,
        output,
        m=m,
        n=n,
        leaves_per_rank=leaves_per_rank,
        k_leaf=k_leaf,
        dg_loader=dg_loader,
    )
    return output


def _sm90_sharded_tree(out: torch.Tensor, tp: int, group: Any) -> None:
    """Reduce disjoint output stripes in rank order, then gather the final BF16 values."""
    # N is divisible by 8, so the last flat chunk also splits evenly across TP ranks.
    m, n = out.shape
    rows = compute_bounded_comm_chunk_rows(m, n, tp)
    budget = min(DEFAULT_MAX_COMM_BYTES // out.element_size(), rows * n * tp)
    stripe = min(out.numel() // tp, budget // (tp + 1) // 128 * 128)
    scratch = out.new_empty((tp + 1, stripe))
    flat = out.view(-1)
    for offset in range(0, flat.numel(), tp * stripe):
        chunk = flat[offset:offset + tp * stripe]
        size = chunk.numel() // tp
        received = scratch[:tp].view(-1)[:chunk.numel()]
        reduced = scratch[tp, :size]
        # Each plane is one rank's partial for the same elements. No NCCL FP reduction.
        dist.all_to_all_single(received, chunk, group=group)  # p2p-exempt: SM90 NCCL byte exchange
        _launch_tree_reduce(received.view(tp, 1, size), reduced.view(1, size))
        _ALL_GATHER_FN(chunk, reduced, group=group)


def _all_gather_fallback(
    out_2d: torch.Tensor,
    *,
    m: int,
    n: int,
    tp_size: int,
    group: Any,
    chunk_rows: int | None,
) -> None:
    """Fallback byte-exact ``dist.all_gather_single`` + canonical tree reduction."""
    bounded_all_gather_fallback(
        out_2d,
        m=m,
        n=n,
        world_size=tp_size,
        group=group,
        chunk_rows=chunk_rows,
        all_gather_fn=_ALL_GATHER_FN,
        reduce_fn=_launch_tree_reduce,
    )


def tp_row_parallel_linear_forward(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    *,
    group: Any = None,
    num_leaves: int = 8,
    tp_size: int | None = None,
    chunk_rows: int | None = None,
    output: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    load_deep_gemm_fn: Callable[[], Any] | None = None,
) -> torch.Tensor:
    """Execute topology-invariant hybrid TP row-parallel linear forward.

    Accepts 2D ``[M, K_local]`` or ND ``[..., K_local]`` BF16 ``x_local`` and
    2D ``[N, K_local]`` BF16 ``w_local``. When ``residual`` is provided, fuses
    exact ``out = bf16(tree_reduce(x @ w^T) + residual)`` directly into the
    SM100 P2P epilogue. The NCCL path adds it after the final tree reduction.
    """
    input_shape = x_local.shape
    if x_local.ndim < 2:
        raise RuntimeError(f"tp_row_parallel_linear_forward requires ndim >= 2, got {tuple(input_shape)}")
    k_local = x_local.shape[-1]
    x_2d = x_local.reshape(-1, k_local)
    if not x_2d.is_contiguous() and x_local.ndim > 2:
        x_2d = x_2d.contiguous()

    m, n, _ = _validate_local_inputs(
        x_2d,
        w_local,
        None if output is None else output.view(x_2d.shape[0], w_local.shape[0]),
    )
    res_2d: torch.Tensor | None = None
    if residual is not None:
        if (
            residual.dtype is not torch.bfloat16
            or residual.device != x_2d.device
            or int(residual.numel()) != m * n
        ):
            raise RuntimeError(
                f"tp_row_parallel_linear residual must be BF16 with {m * n} elements on {x_2d.device}"
            )
        res_2d = residual.reshape(m, n)
        if not res_2d.is_contiguous():
            res_2d = res_2d.contiguous()

    resolved_tp, leaves_per_rank, k_leaf = resolve_tp_tree_geometry(
        k_local,
        num_leaves=num_leaves,
        tp_size=tp_size,
        group=group,
    )

    sm100 = is_sm100(x_2d.device)
    if not sm100 and resolved_tp > 1 and group is None and dist.get_world_size() != resolved_tp:
        raise ValueError(f"SM90 TP={resolved_tp} requires a matching process group")
    is_capturing = torch.cuda.is_current_stream_capturing()
    if output is None:
        if is_capturing:
            raise RuntimeError("tp_row_parallel_linear output must be preallocated during graph capture")
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
    else:
        out_2d = output.view(m, n)

    if m == 0:
        return out_2d.view(*input_shape[:-1], n)

    dg_loader = _default_load_deep_gemm if load_deep_gemm_fn is None else load_deep_gemm_fn
    _ensure_cuda_device(x_2d.device)

    if resolved_tp == 1:
        _run_local_forward_unchecked(
            x_2d,
            w_local,
            out_2d,
            m=m,
            n=n,
            leaves_per_rank=leaves_per_rank,
            k_leaf=k_leaf,
            dg_loader=dg_loader,
        )
        if res_2d is not None:
            torch.add(out_2d, res_2d, out=out_2d)
        return out_2d.view(*input_shape[:-1], n)

    symm_chunk_rows = compute_symm_chunk_rows(n, chunk_rows=chunk_rows)
    ring: SymmSlotRing | None = None
    if symm_chunk_rows > 0 and sm100:
        ring = _get_tp_symm_ring(
            group,
            x_2d.device,
            resolved_tp,
            symm_chunk_rows * n,
        )

    if ring is not None:
        _run_local_forward_unchecked(
            x_2d,
            w_local,
            out_2d,
            m=m,
            n=n,
            leaves_per_rank=leaves_per_rank,
            k_leaf=k_leaf,
            dg_loader=dg_loader,
        )
        if m <= symm_chunk_rows or (
            ring.meta_ptrs_dev is not None
            and ring.epoch_dev is not None
            and is_sm100(x_2d.device)
        ):
            p2p_allreduce_into(
                ring,
                out_2d,
                out_2d,
                m * n,
                is_capturing=is_capturing,
                residual=res_2d,
            )
            return out_2d.view(*input_shape[:-1], n)

        # Large M > symm_chunk_rows: chunked 1-launch NVLink P2P tree reduction
        # keeping comm staging memory <= 40 MiB.
        for r0 in range(0, m, symm_chunk_rows):
            r1 = min(m, r0 + symm_chunk_rows)
            chunk_m = r1 - r0
            out_chunk = out_2d[r0:r1]
            res_chunk = None if res_2d is None else res_2d[r0:r1]
            p2p_allreduce_into(
                ring,
                out_chunk,
                out_chunk,
                chunk_m * n,
                is_capturing=is_capturing,
                residual=res_chunk,
            )
        return out_2d.view(*input_shape[:-1], n)

    # Automatic fallback when SymmetricMemory NVLink P2P is unavailable.
    _run_local_forward_unchecked(
        x_2d,
        w_local,
        out_2d,
        m=m,
        n=n,
        leaves_per_rank=leaves_per_rank,
        k_leaf=k_leaf,
        dg_loader=dg_loader,
    )
    if not sm100 and resolved_tp >= 4 and m >= 1024 and chunk_rows is None:
        _sm90_sharded_tree(out_2d, resolved_tp, group)
    else:
        _all_gather_fallback(
            out_2d,
            m=m,
            n=n,
            tp_size=resolved_tp,
            group=group,
            chunk_rows=chunk_rows,
        )
    if res_2d is not None:
        torch.add(out_2d, res_2d, out=out_2d)
    return out_2d.view(*input_shape[:-1], n)


class _TPRowParallelLinearFn(torch.autograd.Function):
    """Autograd function for topology-invariant row-parallel linear."""

    @staticmethod
    def forward(
        ctx: Any,
        x_local: torch.Tensor,
        w_local: torch.Tensor,
        group: Any,
        num_leaves: int,
        tp_size: int | None,
        chunk_rows: int | None,
    ) -> torch.Tensor:
        input_shape = x_local.shape
        x_2d = x_local.reshape(-1, input_shape[-1]).contiguous()
        w_fwd = (
            w_local
            if w_local.dtype is torch.bfloat16 and w_local.is_contiguous()
            else w_local.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
        )
        out_2d = tp_row_parallel_linear_forward(
            x_2d,
            w_fwd,
            group=group,
            num_leaves=num_leaves,
            tp_size=tp_size,
            chunk_rows=chunk_rows,
        )
        ctx.save_for_backward(x_2d, w_local)
        ctx.input_shape = input_shape
        return out_2d.view(*input_shape[:-1], out_2d.shape[-1])

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        x_2d, w_local = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            w_bwd = (
                w_local
                if w_local.dtype is grad_2d.dtype
                else w_local.to(device=grad_2d.device, dtype=grad_2d.dtype)
            )
            grad_x = torch.mm(grad_2d, w_bwd).view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            x_bwd = x_2d if x_2d.dtype is grad_2d.dtype else x_2d.to(dtype=grad_2d.dtype)
            grad_w = torch.mm(grad_2d.transpose(0, 1), x_bwd)
            if grad_w.dtype != w_local.dtype:
                grad_w = grad_w.to(w_local.dtype)
        return grad_x, grad_w, None, None, None, None


def tp_row_parallel_linear(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    *,
    group: Any = None,
    num_leaves: int = 8,
    tp_size: int | None = None,
    chunk_rows: int | None = None,
) -> torch.Tensor:
    """Topology-invariant row-parallel linear with local backward (0 comm in backward)."""
    return _TPRowParallelLinearFn.apply(
        x_local,
        w_local,
        group,
        num_leaves,
        tp_size,
        chunk_rows,
    )


__all__ = [
    "DEFAULT_MAX_CHUNK_ROWS",
    "DEFAULT_MAX_COMM_BYTES",
    "DEFAULT_MAX_LEAF_BYTES",
    "compute_local_leaf_chunk_rows",
    "effective_max_leaf_bytes",
    "DEFAULT_SYMM_MAX_BYTES",
    "SMALL_M_THRESHOLD",
    "SUPPORTED_NUM_LEAVES",
    "SUPPORTED_TP_SIZES",
    "canonical_bf16_tree_reduce",
    "compute_bounded_comm_chunk_rows",
    "compute_symm_chunk_rows",
    "resolve_tp_tree_geometry",
    "tp_row_parallel_linear",
    "tp_row_parallel_linear_forward",
    "tp_row_parallel_linear_local_forward",
]
