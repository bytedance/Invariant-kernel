# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fast, bit-exact FSDP x EP streaming checkpoint loader for VeOmni.

Eliminates the dominant startup I/O bottlenecks in VeOmni's upstream
``load_model_weights_ep_sharded`` while preserving 100% bit-for-bit equality
with upstream ``ep``-only loading + FSDP2 ``distribute_tensor`` sharding:

1. **FSDP x EP local-shard expert streaming (`ep_fsdp_size`x less I/O & RAM):**
   Inspects each live ``DTensor`` parameter's exact ``device_mesh`` and
   ``placements`` (never hardcoding mesh dimension ordering) and streams only
   this rank's local FSDP x EP slice directly into the parameter's local
   storage:
   - ``Shard(0)`` on ``ep_fsdp`` (1D ``(ep_fsdp,)``, HSDP
     ``(ep_replicate, ep_fsdp)``, or 2D ``(ep_fsdp, ep)`` / ``(ep, ep_fsdp)``
     when evenly divisible): restricts ``converter.for_expert_range(start,
     num_local)`` to only the rank's ``num_ep_local // ep_fsdp_size`` experts.
   - ``Shard(1)`` on ``ep_fsdp`` (VeOmni's default FSDP2 expert layout for
     ``GlmMoeDsa`` / ``PerExpertFusedCheckpointTensorConverter``): reads only
     the rank's contiguous dim-0 row slice of each per-expert ``gate_proj``,
     ``up_proj``, and ``down_proj`` via ``safe_open(...).get_slice()`` and
     skips unneeded ``gate_proj`` / ``up_proj`` keys completely.
   - Dense FSDP ``Shard`` parameters (when not transformed by a tensor-level
     converter): reads only the rank's exact ``Shard.local_shard_size_and_offset``
     slice via ``get_slice()``, skipping disk reads for empty tail shards.
   - Cleanly fails safe to VeOmni's original ``ep``-only + ``dtensor_factory``
     path for uneven ``Shard(0)`` expert splits or unsupported placements.
2. **Zero-key shard skipping:** Filters all checkpoint keys before opening any
   ``.safetensors`` file and skips shard files with zero needed keys completely.
3. **Bounded multi-threaded shard prefetch:** Uses a bounded
   ``ThreadPoolExecutor`` (at most 4 workers / 4 shards in flight) for pure
   read-only safetensors I/O while keeping all converter mutations and parameter
   dispatch deterministic on the main thread.
4. **Zero redundant CPU-offload ``empty_cache()`` & GPU bounces:** Copies
   already-sliced local shards directly into ``orig_tensor.to_local()`` (zero
   CPU->CUDA->CPU round-trip when ``dtensor_to_cpu=True``) and skips per-shard
   ``empty_cache()`` calls on CPU offload.
5. **Post-load Linux page-cache eviction on CPU offload:** When
   ``dtensor_to_cpu=True``, waits for all local ranks to finish reading and
   advises the kernel via ``fdatasync`` + ``posix_fadvise(POSIX_FADV_DONTNEED)``
   (once per node on ``LOCAL_RANK=0``, zero root privileges) to evict the
   checkpoint's ``.safetensors`` file page cache before FSDP2 CPU AdamW
   allocates host optimizer states and pinned memory, preventing cold-node
   page-cache reclaim/NUMA-compaction stalls during the first training steps.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Union

import torch
import torch.distributed as dist

_PREFETCH_MAX_WORKERS: int = 4
_PREFETCH_MAX_IN_FLIGHT: int = 4


def _evict_checkpoint_page_cache(file_paths: Iterable[str]) -> int:
    """Advise the OS kernel to drop clean page-cache pages for checkpoint files.

    Uses ``os.fdatasync`` (best-effort, flushing any dirty writeback pages from
    recent cold weight staging without failing on read-only mounts) followed by
    ``os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)``. Requires no root
    privileges and fails open cleanly on unsupported platforms or filesystems.
    """
    posix_fadvise = getattr(os, "posix_fadvise", None)
    fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is None or fadv_dontneed is None:
        return 0

    evicted = 0
    for path in dict.fromkeys(str(p) for p in file_paths if p):
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            try:
                os.fdatasync(fd)
            except OSError:
                pass
            posix_fadvise(fd, 0, 0, fadv_dontneed)
            evicted += 1
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
    return evicted


@dataclass(frozen=True)
class _DTensorShardPlan:
    """Exact rank-local slice coordinates resolved from a live ``DTensor``."""

    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    dim_offsets: tuple[int, ...]
    dim_even: tuple[bool, ...]
    sharded_dims: frozenset[int]
    mesh_dim_names: tuple[str, ...]
    is_sharded: bool


@dataclass(frozen=True)
class _ExpertTargetPlan:
    """Resolved per-target expert streaming mode for a fused MoE parameter."""

    fused_name: str
    mode: Literal["shard0_local", "shard1_local", "ep_only"]
    expert_start: int
    expert_count: int
    num_experts: int
    expected_shape: tuple[int, ...]
    dispatch_as_local_shard: bool
    is_gate_up: bool = False
    dim1_start: int = 0
    dim1_len: int = 0
    dim1_global: int = 0


@dataclass(frozen=True)
class _Mxfp8SlicePayload:
    """Compact raw MXFP8/NVFP4 weight/scale slice(s) read on a prefetch worker thread."""

    segments: tuple[tuple[torch.Tensor, Optional[torch.Tensor], bool], ...]
    raw_bytes: int
    amax: Optional[torch.Tensor] = None
    outer_scale_denominator: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class _Mxfp8ExpertPlan:
    """Resolved per-target FSDP x EP streaming plan for a 3D MXFP8/NVFP4 fused expert group."""

    fused_name: str
    weight_raw_name: str
    scale_raw_name: Optional[str]
    weight_file: str
    scale_file: Optional[str]
    deinterleave_dim1: bool
    e_start: int
    e_len: int
    dim1_start: int
    dim1_len: int
    dim1_global: int
    expected_full_shape: tuple[int, ...]
    expected_local_shape: tuple[int, ...]
    dispatch_as_local_shard: bool
    amax_raw_name: Optional[str] = None
    amax_file: Optional[str] = None
    outer_scale_denom_raw_name: Optional[str] = None
    outer_scale_denom_file: Optional[str] = None


@dataclass(frozen=True)
class _ReadSpec:
    """One pure read-only safetensors fetch planned for a shard file."""

    kind: Literal[
        "expert_full",
        "expert_dim1",
        "whole_convert",
        "buffer",
        "ep_persistent",
        "ep_direct_local",
        "ep_mxfp8_local",
        "ep_dim0",
        "dense_local",
        "dense_full",
    ]
    raw_name: str
    bare_name: str
    dest_name: str
    proj_name: str = ""
    expert_id: int = -1
    row_slice: Optional[tuple[int, int]] = None
    expected_dim0: int = 0
    zero_pad: bool = False
    ep_target0: int = 0
    ep_para_rank: int = 0
    ep_expected_full0: int = 0
    dt_plan: Optional[_DTensorShardPlan] = None
    ep_in_mesh: bool = False
    persistent_param: Any = None
    mxfp8_plan: Optional[_Mxfp8ExpertPlan] = None
    scale_file_path: Optional[str] = None
    amax_file_path: Optional[str] = None
    outer_scale_denom_file_path: Optional[str] = None


def _resolve_dtensor_shard_plan(parameter: torch.Tensor) -> Optional[_DTensorShardPlan]:
    """Compute exact rank-local shard offsets from a ``DTensor`` without hardcoding mesh order.

    Mirrors PyTorch ``distribute_tensor`` placement application order (mesh dim
    ``0 .. ndim - 1``) using ``Shard.local_shard_size_and_offset``. Returns
    ``None`` for non-DTensors, unsupported placements (e.g. ``Partial`` or
    ``_StridedShard``), nested uneven splits on the same tensor dim, or any
    shape mismatch against ``parameter.to_local().shape``.
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard

    if not isinstance(parameter, DTensor):
        return None

    device_mesh = parameter.device_mesh
    placements = tuple(parameter.placements)
    if len(placements) != device_mesh.ndim:
        return None

    global_shape = tuple(int(s) for s in parameter.shape)
    local_shape = tuple(int(s) for s in parameter.to_local().shape)
    if len(global_shape) != len(local_shape):
        return None

    curr_shape = list(global_shape)
    dim_offsets = [0] * len(global_shape)
    dim_even = [True] * len(global_shape)
    sharded_dims: set[int] = set()
    my_coord = device_mesh.get_coordinate()
    if my_coord is None:
        return None

    for mesh_dim, placement in enumerate(placements):
        if isinstance(placement, Replicate):
            continue
        if type(placement) is not Shard:
            return None
        dim = placement.dim + len(global_shape) if placement.dim < 0 else placement.dim
        if not 0 <= dim < len(global_shape):
            return None
        mesh_size = int(device_mesh.size(mesh_dim))
        mesh_rank = int(my_coord[mesh_dim])
        if not dim_even[dim]:
            # A second Shard on a previously unevenly-sharded dimension is not
            # represented by a single uniform offset formula; fall back cleanly.
            return None
        if curr_shape[dim] % mesh_size != 0:
            dim_even[dim] = False
        local_sz, local_off = Shard.local_shard_size_and_offset(
            curr_shape[dim], mesh_size, mesh_rank
        )
        local_sz_i = int(local_sz)
        local_off_i = int(local_off)
        dim_offsets[dim] += local_off_i
        curr_shape[dim] = local_sz_i
        if mesh_size > 1:
            sharded_dims.add(dim)

    if tuple(curr_shape) != local_shape:
        return None

    mesh_dim_names = tuple(str(n) for n in (device_mesh.mesh_dim_names or ()))
    is_sharded = tuple(curr_shape) != global_shape or any(o != 0 for o in dim_offsets)
    return _DTensorShardPlan(
        global_shape=global_shape,
        local_shape=local_shape,
        dim_offsets=tuple(dim_offsets),
        dim_even=tuple(dim_even),
        sharded_dims=frozenset(sharded_dims),
        mesh_dim_names=mesh_dim_names,
        is_sharded=is_sharded,
    )


def _is_standard_per_expert_fused_converter(converter: Any) -> bool:
    """Return True iff ``converter`` uses VeOmni's unmodified per-expert gate/up/down fusion."""
    if converter is None:
        return False
    from veomni.models._moe_per_expert_converter import PerExpertFusedCheckpointTensorConverter

    return (
        isinstance(converter, PerExpertFusedCheckpointTensorConverter)
        and type(converter).convert is PerExpertFusedCheckpointTensorConverter.convert
    )


class _Dim1SlicedPerExpertAccumulator:
    """Main-thread accumulator for ``Shard(1)`` FSDP x EP per-expert stacking.

    Produces the exact bit-identical rank-local ``Shard(1)`` slice of
    ``PerExpertFusedCheckpointTensorConverter`` outputs (``gate_up_proj`` and
    ``down_proj``) while reading only the required dim-0 rows of each per-expert
    checkpoint tensor and skipping unneeded ``gate_proj`` / ``up_proj`` keys.
    """

    def __init__(self, plan: _ExpertTargetPlan, model_name: str = "MoE") -> None:
        self.plan = plan
        self.model_name = model_name
        self._buffers: dict[str, dict[int, torch.Tensor]] = {}
        self._stacked: dict[str, torch.Tensor] = {}
        self._emitted = False

        d1_start = plan.dim1_start
        d1_end = plan.dim1_start + plan.dim1_len
        if plan.is_gate_up:
            half = plan.dim1_global // 2
            self._expected_rows = half
            g_start, g_end = max(0, d1_start), min(half, d1_end)
            u_start, u_end = max(0, d1_start - half), min(half, d1_end - half)
            self._proj_slices: dict[str, tuple[int, int]] = {}
            if g_start < g_end:
                self._proj_slices["gate_proj"] = (g_start, g_end)
            if u_start < u_end:
                self._proj_slices["up_proj"] = (u_start, u_end)
        else:
            self._expected_rows = plan.dim1_global
            self._proj_slices = {"down_proj": (d1_start, d1_end)}

    def row_slice_for_proj(self, proj_name: str) -> Optional[tuple[int, int, int]]:
        """Return ``(row_start, row_end, expected_rows)`` or ``None`` if unneeded."""
        bounds = self._proj_slices.get(proj_name)
        if bounds is None:
            return None
        return bounds[0], bounds[1], self._expected_rows

    def add(self, raw_name: str, proj_name: str, expert_id: int, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        if tensor.dtype.is_floating_point and tensor.element_size() == 1:
            raise ValueError(
                f"{raw_name} is {tensor.dtype}: the {self.model_name} checkpoint converter does not "
                "dequantize block-scaled FP8 experts. Load a BF16 checkpoint (dequantize the FP8 release first)."
            )
        local_idx = expert_id - self.plan.expert_start
        if not 0 <= local_idx < self.plan.expert_count:
            raise ValueError(
                f"{raw_name}: expert {expert_id} is outside range "
                f"[{self.plan.expert_start}, {self.plan.expert_start + self.plan.expert_count})."
            )
        if proj_name not in self._proj_slices:
            return None

        buf = self._buffers.setdefault(proj_name, {})
        buf[local_idx] = tensor
        if len(buf) < self.plan.expert_count:
            return None

        stacked = torch.stack([buf[i] for i in range(self.plan.expert_count)], dim=0)
        del self._buffers[proj_name]

        if len(self._proj_slices) == 1:
            self._emitted = True
            return stacked

        self._stacked[proj_name] = stacked
        if "gate_proj" in self._stacked and "up_proj" in self._stacked:
            gate = self._stacked.pop("gate_proj")
            up = self._stacked.pop("up_proj")
            self._emitted = True
            return torch.cat([gate, up], dim=1)
        return None

    def finalize(self) -> None:
        errors: list[str] = []
        if self._buffers:
            unflushed = {k: len(v) for k, v in self._buffers.items()}
            errors.append(
                f"unflushed per-expert dim-1 buffer (expected {self.plan.expert_count}): {unflushed}"
            )
        if self._stacked:
            errors.append(f"unflushed stacked dim-1 buffer: {sorted(self._stacked)}")
        if not self._emitted:
            errors.append(f"target '{self.plan.fused_name}' never emitted")
        if errors:
            raise RuntimeError(
                f"{self.model_name} checkpoint converter: incomplete checkpoint detected for "
                f"'{self.plan.fused_name}'. " + "; ".join(errors)
            )


def _dispatch_local_dtensor_shard(
    module: torch.nn.Module,
    name: str,
    tensor: torch.Tensor,
) -> None:
    """Copy an already-sliced rank-local shard directly into a ``DTensor`` parameter's storage.

    Preserves exact ``_dispatch_parameter(..., tensor_is_local_dtensor_shard=True)``
    semantics (dtype cast, shape verification, in-place copy preserving pinned
    host storage under ``CPUOffloadPolicy``) while avoiding ``DTensor.from_local``'s
    spurious CPU -> CUDA -> CPU transfer when ``orig_tensor``'s mesh is on CUDA
    and its local storage is offloaded on CPU.
    """
    from torch.distributed.tensor import DTensor
    from veomni.models.checkpoint import weights as veomni_weights

    submod, local_name = veomni_weights._find_submodule(module, name)
    orig_tensor = submod._parameters[local_name].data
    if not isinstance(orig_tensor, DTensor):
        raise RuntimeError(
            f"Local DTensor shard dispatch expected a DTensor parameter for '{name}', got {type(orig_tensor).__name__}."
        )
    local_target = orig_tensor.to_local()
    if tuple(tensor.shape) != tuple(local_target.shape):
        raise RuntimeError(
            f"Local DTensor shard shape mismatch for {name}: "
            f"loaded {tuple(tensor.shape)}, expected {tuple(local_target.shape)}."
        )
    if local_target.numel() == 0:
        return
    # BF16 -> FP32 is an exact lossless bit-shift (u16 << 16); copying directly
    # into local_target avoids allocating a 2x FP32 host temporary and halves
    # H2D bytes when local_target is on CUDA. For any narrowing/other cast, cast
    # on CPU first to match VeOmni's ``tensor.to(dtype=orig_tensor.dtype)``.
    if tensor.dtype != local_target.dtype and not (
        tensor.dtype is torch.bfloat16 and local_target.dtype is torch.float32
    ):
        tensor = tensor.to(dtype=local_target.dtype)
    local_target.copy_(tensor)


def _read_ep_direct_local_slice(sl: Any, spec: _ReadSpec) -> torch.Tensor:
    """Read an already-fused ExtraParallel parameter's combined EP x FSDP local slice."""
    dt_plan = spec.dt_plan
    assert dt_plan is not None
    real_shape = tuple(int(s) for s in sl.get_shape())

    if spec.ep_in_mesh:
        expected_full_shape = dt_plan.global_shape
        dim0_start = dt_plan.dim_offsets[0]
        dim0_len = dt_plan.local_shape[0]
    else:
        expected_full_shape = (spec.ep_expected_full0, *dt_plan.global_shape[1:])
        dim0_start = spec.ep_para_rank * spec.ep_target0 + dt_plan.dim_offsets[0]
        dim0_len = dt_plan.local_shape[0]

    if len(real_shape) != len(expected_full_shape):
        raise RuntimeError(
            f"{spec.dest_name}: checkpoint shape {real_shape} does not match model rank {len(expected_full_shape)}."
        )
    if real_shape[0] > expected_full_shape[0]:
        raise RuntimeError(
            f"{spec.dest_name}: checkpoint dim0={real_shape[0]} exceeds model dim0={expected_full_shape[0]}."
        )
    if not spec.zero_pad and real_shape[0] != expected_full_shape[0]:
        raise RuntimeError(
            f"{spec.dest_name}: checkpoint dim0={real_shape[0]} != model dim0={expected_full_shape[0]} "
            "(no dim-0 zero-pad converter for this key)."
        )
    for dim in range(1, len(real_shape)):
        if real_shape[dim] != expected_full_shape[dim]:
            raise RuntimeError(
                f"{spec.dest_name}: checkpoint dimension {dim}={real_shape[dim]} does not match "
                f"model dimension {expected_full_shape[dim]}."
            )

    r0_start = min(dim0_start, real_shape[0])
    r0_end = min(dim0_start + dim0_len, real_shape[0])
    slices = [slice(r0_start, r0_end)]
    for dim in range(1, len(real_shape)):
        off = dt_plan.dim_offsets[dim]
        sz = dt_plan.local_shape[dim]
        slices.append(slice(off, off + sz))
    tensor = sl[tuple(slices)]
    if tensor.shape[0] < dim0_len:
        pad = torch.zeros((dim0_len - tensor.shape[0], *tuple(tensor.shape[1:])), dtype=tensor.dtype)
        tensor = torch.cat([tensor, pad], dim=0)
    if tuple(tensor.shape) != dt_plan.local_shape:
        raise RuntimeError(
            f"{spec.dest_name}: loaded local shape {tuple(tensor.shape)} does not match expected {dt_plan.local_shape}."
        )
    return tensor


def _read_dense_local_slice(f: Any, spec: _ReadSpec) -> torch.Tensor:
    """Read a non-ExtraParallel FSDP parameter's exact rank-local slice."""
    dt_plan = spec.dt_plan
    assert dt_plan is not None
    max_dim0 = spec.expected_dim0 if spec.expected_dim0 > 0 else 0
    if not dt_plan.is_sharded:
        if max_dim0 > 0:
            sl = f.get_slice(spec.raw_name)
            real_shape = tuple(int(s) for s in sl.get_shape())
            if real_shape[0] < max_dim0 or (max_dim0, *real_shape[1:]) != dt_plan.global_shape:
                raise RuntimeError(
                    f"{spec.dest_name}: checkpoint shape {real_shape} (unpad dim0={max_dim0}) "
                    f"does not match model shape {dt_plan.global_shape}."
                )
            return sl[:max_dim0]
        tensor = f.get_tensor(spec.raw_name)
        if tuple(tensor.shape) != dt_plan.global_shape:
            raise RuntimeError(
                f"{spec.dest_name}: checkpoint shape {tuple(tensor.shape)} does not match "
                f"model shape {dt_plan.global_shape}."
            )
        return tensor

    sl = f.get_slice(spec.raw_name)
    real_shape = tuple(int(s) for s in sl.get_shape())
    if max_dim0 > 0:
        if real_shape[0] < max_dim0 or (max_dim0, *real_shape[1:]) != dt_plan.global_shape:
            raise RuntimeError(
                f"{spec.dest_name}: checkpoint shape {real_shape} (unpad dim0={max_dim0}) "
                f"does not match model shape {dt_plan.global_shape}."
            )
    elif real_shape != dt_plan.global_shape:
        raise RuntimeError(
            f"{spec.dest_name}: checkpoint shape {real_shape} does not match model shape {dt_plan.global_shape}."
        )
    if dt_plan.sharded_dims == frozenset({0}):
        off0 = dt_plan.dim_offsets[0]
        sz0 = dt_plan.local_shape[0]
        return sl[off0 : off0 + sz0]
    slices = tuple(slice(o, o + s) for o, s in zip(dt_plan.dim_offsets, dt_plan.local_shape))
    return sl[slices]


def _read_ep_mxfp8_local_payload(
    f_weight: Any,
    spec: _ReadSpec,
) -> _Mxfp8SlicePayload:
    """Read only this rank's FSDP x EP slice of a 3D MXFP8 or NVFP4 expert weight group."""
    from veomni.models.checkpoint import weights as veomni_weights

    plan = spec.mxfp8_plan
    assert plan is not None
    w_sl = f_weight.get_slice(plan.weight_raw_name)
    real_w_shape = tuple(int(s) for s in w_sl.get_shape())
    is_nvfp4 = (
        plan.amax_raw_name is not None
        or (
            len(real_w_shape) == len(plan.expected_full_shape)
            and real_w_shape[:-1] == plan.expected_full_shape[:-1]
            and real_w_shape[-1] * 2 == plan.expected_full_shape[-1]
        )
    )
    if is_nvfp4:
        if (
            real_w_shape[:-1] != plan.expected_full_shape[:-1]
            or real_w_shape[-1] * 2 != plan.expected_full_shape[-1]
        ):
            raise RuntimeError(
                f"{plan.fused_name}: NVFP4 checkpoint weight shape {real_w_shape} does not match "
                f"expected unpacked full shape {plan.expected_full_shape}."
            )
    elif real_w_shape != plan.expected_full_shape:
        raise RuntimeError(
            f"{plan.fused_name}: checkpoint weight shape {real_w_shape} does not match "
            f"expected full shape {plan.expected_full_shape}."
        )

    e0, e1 = plan.e_start, plan.e_start + plan.e_len
    d0, d1 = plan.dim1_start, plan.dim1_start + plan.dim1_len

    amax_t: Optional[torch.Tensor] = None
    denom_t: Optional[torch.Tensor] = None
    extra_bytes = 0
    if plan.amax_raw_name is not None or plan.outer_scale_denom_raw_name is not None:
        opened_extra: dict[str, Any] = {}
        try:
            def _open_extra(file_key: Optional[str], file_path: Optional[str]) -> Any:
                if file_key == plan.weight_file:
                    return f_weight
                assert file_path is not None
                handle = opened_extra.get(file_path)
                if handle is None:
                    handle = veomni_weights.safe_open(file_path, framework="pt", device="cpu")
                    handle.__enter__()
                    opened_extra[file_path] = handle
                return handle

            if plan.amax_raw_name is not None:
                f_amax = _open_extra(plan.amax_file, spec.amax_file_path)
                amax_sl = f_amax.get_slice(plan.amax_raw_name)
                amax_shape = tuple(int(s) for s in amax_sl.get_shape())
                if len(amax_shape) == 1 and amax_shape[0] == plan.expected_full_shape[0]:
                    amax_t = amax_sl[e0:e1]
                else:
                    amax_t = f_amax.get_tensor(plan.amax_raw_name)
                extra_bytes += amax_t.numel() * amax_t.element_size()

            if plan.outer_scale_denom_raw_name is not None:
                f_denom = _open_extra(plan.outer_scale_denom_file, spec.outer_scale_denom_file_path)
                denom_t = f_denom.get_tensor(plan.outer_scale_denom_raw_name)
                extra_bytes += denom_t.numel() * denom_t.element_size()
        finally:
            for handle in opened_extra.values():
                handle.__exit__(None, None, None)

    def _slice_with_scale(s_sl: Any | None) -> _Mxfp8SlicePayload:
        if s_sl is not None:
            real_s_shape = tuple(int(s) for s in s_sl.get_shape())
            group_size = 16 if is_nvfp4 else 32
            expected_k = plan.expected_full_shape[-1]
            if real_s_shape[:-1] != real_w_shape[:-1] or real_s_shape[-1] * group_size != expected_k:
                raise RuntimeError(
                    f"{plan.fused_name}: checkpoint scale shape {real_s_shape} does not match "
                    f"weight shape {real_w_shape} (expected_k={expected_k}, group_size={group_size})."
                )

        segments: list[tuple[torch.Tensor, Optional[torch.Tensor], bool]] = []
        raw_bytes = extra_bytes

        if not plan.deinterleave_dim1:
            w_t = w_sl[e0:e1, d0:d1, :]
            s_t = s_sl[e0:e1, d0:d1, :] if s_sl is not None else None
            raw_bytes += w_t.numel() * w_t.element_size()
            if s_t is not None:
                raw_bytes += s_t.numel() * s_t.element_size()
            segments.append((w_t, s_t, False))
        elif d0 == 0 and d1 == plan.dim1_global:
            # Reading full dim-1 contiguously is faster on disk than two strided passes.
            w_t = w_sl[e0:e1, :, :]
            s_t = s_sl[e0:e1, :, :] if s_sl is not None else None
            raw_bytes += w_t.numel() * w_t.element_size()
            if s_t is not None:
                raw_bytes += s_t.numel() * s_t.element_size()
            segments.append((w_t, s_t, True))
        else:
            half = plan.dim1_global // 2
            g0, g1 = max(0, d0), min(half, d1)
            u0, u1 = max(0, d0 - half), min(half, d1 - half)
            if g0 < g1:
                w_g = w_sl[e0:e1, 2 * g0 : 2 * g1 : 2, :]
                s_g = s_sl[e0:e1, 2 * g0 : 2 * g1 : 2, :] if s_sl is not None else None
                raw_bytes += w_g.numel() * w_g.element_size()
                if s_g is not None:
                    raw_bytes += s_g.numel() * s_g.element_size()
                segments.append((w_g, s_g, False))
            if u0 < u1:
                w_u = w_sl[e0:e1, 2 * u0 + 1 : 2 * u1 + 1 : 2, :]
                s_u = s_sl[e0:e1, 2 * u0 + 1 : 2 * u1 + 1 : 2, :] if s_sl is not None else None
                raw_bytes += w_u.numel() * w_u.element_size()
                if s_u is not None:
                    raw_bytes += s_u.numel() * s_u.element_size()
                segments.append((w_u, s_u, False))

        return _Mxfp8SlicePayload(
            segments=tuple(segments),
            raw_bytes=raw_bytes,
            amax=amax_t,
            outer_scale_denominator=denom_t,
        )

    if plan.scale_raw_name is None:
        return _slice_with_scale(None)
    if plan.scale_file == plan.weight_file:
        return _slice_with_scale(f_weight.get_slice(plan.scale_raw_name))
    assert spec.scale_file_path is not None
    with veomni_weights.safe_open(spec.scale_file_path, framework="pt", device="cpu") as f_scale:
        return _slice_with_scale(f_scale.get_slice(plan.scale_raw_name))


def _read_shard_file(file_path: str, specs: list[_ReadSpec]) -> list[tuple[_ReadSpec, Any]]:
    """Pure read-only worker function fetching all planned tensors/slices from one shard."""
    from veomni.models.checkpoint import weights as veomni_weights

    results: list[tuple[_ReadSpec, Any]] = []
    with veomni_weights.safe_open(file_path, framework="pt", device="cpu") as f:
        for spec in specs:
            kind = spec.kind
            if kind in ("expert_full", "whole_convert", "buffer", "dense_full"):
                payload: Any = f.get_tensor(spec.raw_name)
            elif kind == "expert_dim1":
                sl = f.get_slice(spec.raw_name)
                real_shape = tuple(int(s) for s in sl.get_shape())
                if not real_shape or real_shape[0] != spec.expected_dim0:
                    raise RuntimeError(
                        f"{spec.raw_name}: expected dim0={spec.expected_dim0} for Shard(1) expert slice, "
                        f"got checkpoint shape {real_shape}."
                    )
                assert spec.row_slice is not None
                r0, r1 = spec.row_slice
                payload = sl[r0:r1]
            elif kind == "dense_local":
                payload = _read_dense_local_slice(f, spec)
            elif kind == "ep_direct_local":
                payload = _read_ep_direct_local_slice(f.get_slice(spec.raw_name), spec)
            elif kind == "ep_mxfp8_local":
                payload = _read_ep_mxfp8_local_payload(f, spec)
            elif kind == "ep_persistent":
                payload = veomni_weights._read_persistent_extra_parallel_slice(
                    f.get_slice(spec.raw_name),
                    name=spec.dest_name,
                    parameter=spec.persistent_param,
                    zero_pad_dim0=spec.zero_pad,
                )
            elif kind == "ep_dim0":
                payload = veomni_weights._read_ep_dim0_slice(
                    f.get_slice(spec.raw_name),
                    name=spec.dest_name,
                    target0=spec.ep_target0,
                    para_rank=spec.ep_para_rank,
                    expected_full0=spec.ep_expected_full0,
                    zero_pad=spec.zero_pad,
                )
            else:
                raise RuntimeError(f"Unknown fast stream load spec kind: {kind!r}")
            results.append((spec, payload))
    return results


@torch.no_grad()
def load_model_weights_ep_sharded_fast(
    model: Union["torch.nn.Module", Any],
    weights_path: str,
    init_device: Literal["cpu", "cuda", "npu"] = "cuda",
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]] = None,
    **kwargs: Any,
) -> None:
    """Drop-in fast, bit-identical replacement for VeOmni's ``load_model_weights_ep_sharded``."""
    from torch.distributed.tensor import DTensor
    from tqdm import tqdm
    from veomni.distributed.parallel_plan import get_runtime_parallel_plan
    from veomni.distributed.parallel_state import get_parallel_state
    from veomni.lora.weight_loading import make_peft_key_mapper
    from veomni.models.checkpoint import weights as veomni_weights
    from veomni.models.checkpoint.convert import (
        checkpoint_converter_fused_expert_target,
        checkpoint_converter_is_dim0_zero_pad,
        checkpoint_converter_record_skip_without_loading,
        checkpoint_converter_should_skip_without_loading,
        checkpoint_converter_supports_expert_streaming,
        get_checkpoint_tensor_converter,
        maybe_convert_checkpoint_tensor,
    )
    from veomni.models.checkpoint.moe_map import PER_EXPERT_SPLIT_TO_FUSED_PATTERN

    is_peft_model = kwargs.get("is_peft_model", False)
    adapter_path = kwargs.get("adapter_path", None)

    converter = get_checkpoint_tensor_converter(model)
    if converter is None and is_peft_model:
        converter = get_checkpoint_tensor_converter(model.get_base_model())

    parallel_plan = get_runtime_parallel_plan(model)
    if parallel_plan is None or not getattr(parallel_plan, "extra_parallel_plan", None):
        raise NotImplementedError("ep_sharded_stream_load requires a model with an ExtraParallel parallel_plan.")

    _apply_peft_override = make_peft_key_mapper(model, is_peft_model)

    for _pname, _pplan in parallel_plan.extra_parallel_plan.items():
        for _fqn_pattern, _placement in _pplan.items():
            _dim = getattr(_placement, "dim", None)
            if _dim is not None and _dim != 0:
                raise NotImplementedError(
                    f"ep_sharded_stream_load only supports dim-0 ExtraParallel sharding (Shard(0)); "
                    f"'{_pname}' pattern '{_fqn_pattern}' uses Shard({_dim})."
                )

    buffer_dict = {name: buffer.clone() for name, buffer in model.named_buffers()}
    params_by_name = dict(model.named_parameters())
    param_shapes = {name: tuple(p.shape) for name, p in params_by_name.items()}
    parameter_names_to_load = set(param_shapes.keys())

    parallel_state = get_parallel_state()
    key_to_file, file_to_path = veomni_weights._resolve_safetensors_shards(weights_path, **kwargs)
    is_standard_per_expert = _is_standard_per_expert_fused_converter(converter)

    def _converter_transforms(bare_name: str) -> bool:
        return (
            converter is not None
            and converter.can_handle(bare_name)
            and not checkpoint_converter_is_dim0_zero_pad(converter, bare_name)
        )

    def _build_expert_target_plan(fused_name: str, bare_fused_name: str) -> _ExpertTargetPlan:
        target_shape = param_shapes[fused_name]
        target0 = target_shape[0]
        shard_group = parallel_plan._get_shard_parameter_groupname(fused_name)
        spec_info = getattr(model, "_fqn2spec_info", {}).get(fused_name)
        if shard_group is not None and spec_info is not None and spec_info.persistent_fsdp_shard_dim is not None:
            raise NotImplementedError(
                f"ep_sharded_stream_load: converter target '{fused_name}' is a persistent ExtraParallel parameter."
            )

        parameter = params_by_name[fused_name]
        dt_plan = _resolve_dtensor_shard_plan(parameter)
        is_gate_up = bare_fused_name.endswith(".gate_up_proj")

        if shard_group is None:
            ep_base_start = 0
            num_experts = target0
            ep_in_mesh = False
        elif dt_plan is not None and shard_group in dt_plan.mesh_dim_names:
            # 2D (or 3D HSDP) DTensor carrying both ExtraParallel and FSDP axes.
            ep_base_start = 0
            num_experts = target0
            ep_in_mesh = True
        else:
            _, para_rank, expected_full0 = veomni_weights._ep_dim0_slice_meta(parallel_state, shard_group, target0)
            ep_base_start = para_rank * target0
            num_experts = expected_full0
            ep_in_mesh = False

        if dt_plan is not None:
            if ep_in_mesh:
                if (
                    dt_plan.sharded_dims == frozenset({0})
                    and dt_plan.dim_even[0]
                    and dt_plan.local_shape[0] > 0
                ):
                    return _ExpertTargetPlan(
                        fused_name=fused_name,
                        mode="shard0_local",
                        expert_start=dt_plan.dim_offsets[0],
                        expert_count=dt_plan.local_shape[0],
                        num_experts=num_experts,
                        expected_shape=dt_plan.local_shape,
                        dispatch_as_local_shard=True,
                        is_gate_up=is_gate_up,
                    )
                if (
                    is_standard_per_expert
                    and dt_plan.sharded_dims == frozenset({0, 1})
                    and dt_plan.dim_even[0]
                    and dt_plan.dim_even[1]
                    and dt_plan.local_shape[0] > 0
                    and dt_plan.local_shape[1] > 0
                    and (not is_gate_up or dt_plan.global_shape[1] % 2 == 0)
                ):
                    return _ExpertTargetPlan(
                        fused_name=fused_name,
                        mode="shard1_local",
                        expert_start=dt_plan.dim_offsets[0],
                        expert_count=dt_plan.local_shape[0],
                        num_experts=num_experts,
                        expected_shape=dt_plan.local_shape,
                        dispatch_as_local_shard=True,
                        is_gate_up=is_gate_up,
                        dim1_start=dt_plan.dim_offsets[1],
                        dim1_len=dt_plan.local_shape[1],
                        dim1_global=dt_plan.global_shape[1],
                    )
            else:
                if (
                    dt_plan.sharded_dims == frozenset({0})
                    and dt_plan.dim_even[0]
                    and dt_plan.local_shape[0] > 0
                ):
                    return _ExpertTargetPlan(
                        fused_name=fused_name,
                        mode="shard0_local",
                        expert_start=ep_base_start + dt_plan.dim_offsets[0],
                        expert_count=dt_plan.local_shape[0],
                        num_experts=num_experts,
                        expected_shape=dt_plan.local_shape,
                        dispatch_as_local_shard=True,
                        is_gate_up=is_gate_up,
                    )
                if (
                    is_standard_per_expert
                    and dt_plan.sharded_dims == frozenset({1})
                    and dt_plan.dim_even[1]
                    and dt_plan.local_shape[1] > 0
                    and (not is_gate_up or dt_plan.global_shape[1] % 2 == 0)
                ):
                    return _ExpertTargetPlan(
                        fused_name=fused_name,
                        mode="shard1_local",
                        expert_start=ep_base_start,
                        expert_count=target0,
                        num_experts=num_experts,
                        expected_shape=dt_plan.local_shape,
                        dispatch_as_local_shard=True,
                        is_gate_up=is_gate_up,
                        dim1_start=dt_plan.dim_offsets[1],
                        dim1_len=dt_plan.local_shape[1],
                        dim1_global=dt_plan.global_shape[1],
                    )
                if not dt_plan.is_sharded:
                    # e.g. ep_fsdp_size == 1 or fully replicated DTensor: same EP
                    # expert range, still avoids CPU->CUDA->CPU bounce on CPU offload.
                    return _ExpertTargetPlan(
                        fused_name=fused_name,
                        mode="shard0_local",
                        expert_start=ep_base_start,
                        expert_count=target0,
                        num_experts=num_experts,
                        expected_shape=dt_plan.local_shape,
                        dispatch_as_local_shard=True,
                        is_gate_up=is_gate_up,
                    )

        # Clean fail-safe to VeOmni's original EP-only range + dtensor_factory.
        return _ExpertTargetPlan(
            fused_name=fused_name,
            mode="ep_only",
            expert_start=ep_base_start,
            expert_count=target0,
            num_experts=num_experts,
            expected_shape=target_shape,
            dispatch_as_local_shard=False,
            is_gate_up=is_gate_up,
        )

    # Up-front scan over checkpoint key metadata (zero shard file I/O).
    expert_converters: dict[tuple[int, int], Any] = {}
    dim1_accumulators: dict[str, _Dim1SlicedPerExpertAccumulator] = {}
    expert_plans: dict[str, _ExpertTargetPlan] = {}
    mxfp8_plans_by_weight_raw: dict[str, _Mxfp8ExpertPlan] = {}
    mxfp8_scale_raw_keys: set[str] = set()
    supports_expert_streaming = checkpoint_converter_supports_expert_streaming(converter)
    fused_mxfp8_target_fn = getattr(converter, "fused_mxfp8_expert_target", None) if converter is not None else None
    resolve_direct_target_fn = getattr(converter, "resolve_direct_target", None) if converter is not None else None
    unbuilt_expert_keys: set[str] = set()

    def _build_mxfp8_expert_plan(
        fused_name: str,
        weight_raw: str,
        scale_raw: Optional[str],
        deinterleave: bool,
        *,
        amax_raw: Optional[str] = None,
        outer_scale_denom_raw: Optional[str] = None,
    ) -> _Mxfp8ExpertPlan:
        target_shape = param_shapes[fused_name]
        if len(target_shape) != 3:
            raise NotImplementedError(
                f"ep_sharded_stream_load: MXFP8 expert target '{fused_name}' must be 3D, got {target_shape}."
            )
        target0 = target_shape[0]
        shard_group = parallel_plan._get_shard_parameter_groupname(fused_name)
        spec_info = getattr(model, "_fqn2spec_info", {}).get(fused_name)
        if shard_group is not None and spec_info is not None and spec_info.persistent_fsdp_shard_dim is not None:
            raise NotImplementedError(
                f"ep_sharded_stream_load: MXFP8 expert target '{fused_name}' is a persistent ExtraParallel parameter."
            )

        parameter = params_by_name[fused_name]
        dt_plan = _resolve_dtensor_shard_plan(parameter)

        if shard_group is None:
            ep_base_start = 0
            expected_full0 = target0
            ep_in_mesh = False
        elif dt_plan is not None and shard_group in dt_plan.mesh_dim_names:
            ep_base_start = 0
            expected_full0 = target0
            ep_in_mesh = True
        else:
            _, para_rank, expected_full0 = veomni_weights._ep_dim0_slice_meta(parallel_state, shard_group, target0)
            ep_base_start = para_rank * target0
            ep_in_mesh = False

        expected_full_shape = (expected_full0, target_shape[1], target_shape[2])
        if (
            dt_plan is not None
            and dt_plan.sharded_dims.issubset({0, 1})
            and all(sz > 0 for sz in dt_plan.local_shape)
            and (0 not in dt_plan.sharded_dims or dt_plan.dim_even[0])
            and (1 not in dt_plan.sharded_dims or dt_plan.dim_even[1])
            and (not deinterleave or expected_full_shape[1] % 2 == 0)
        ):
            e_start = dt_plan.dim_offsets[0] if ep_in_mesh else (ep_base_start + dt_plan.dim_offsets[0])
            e_len = dt_plan.local_shape[0]
            dim1_start = dt_plan.dim_offsets[1]
            dim1_len = dt_plan.local_shape[1]
            return _Mxfp8ExpertPlan(
                fused_name=fused_name,
                weight_raw_name=weight_raw,
                scale_raw_name=scale_raw,
                weight_file=key_to_file[weight_raw],
                scale_file=key_to_file[scale_raw] if scale_raw is not None else None,
                deinterleave_dim1=deinterleave,
                e_start=e_start,
                e_len=e_len,
                dim1_start=dim1_start,
                dim1_len=dim1_len,
                dim1_global=expected_full_shape[1],
                expected_full_shape=expected_full_shape,
                expected_local_shape=dt_plan.local_shape,
                dispatch_as_local_shard=True,
                amax_raw_name=amax_raw,
                amax_file=key_to_file[amax_raw] if amax_raw is not None else None,
                outer_scale_denom_raw_name=outer_scale_denom_raw,
                outer_scale_denom_file=(
                    key_to_file[outer_scale_denom_raw] if outer_scale_denom_raw is not None else None
                ),
            )

        return _Mxfp8ExpertPlan(
            fused_name=fused_name,
            weight_raw_name=weight_raw,
            scale_raw_name=scale_raw,
            weight_file=key_to_file[weight_raw],
            scale_file=key_to_file[scale_raw] if scale_raw is not None else None,
            deinterleave_dim1=deinterleave,
            e_start=ep_base_start,
            e_len=target0,
            dim1_start=0,
            dim1_len=expected_full_shape[1],
            dim1_global=expected_full_shape[1],
            expected_full_shape=expected_full_shape,
            expected_local_shape=target_shape,
            dispatch_as_local_shard=False,
            amax_raw_name=amax_raw,
            amax_file=key_to_file[amax_raw] if amax_raw is not None else None,
            outer_scale_denom_raw_name=outer_scale_denom_raw,
            outer_scale_denom_file=(
                key_to_file[outer_scale_denom_raw] if outer_scale_denom_raw is not None else None
            ),
        )

    if converter is not None:
        expert_ranges: dict[tuple[int, int], str] = {}
        expert_key_counts: dict[str, dict[int, int]] = {}
        num_experts_by_target: dict[str, int] = {}
        mxfp8_pairs: dict[str, dict[str, Any]] = {}
        for raw_name in key_to_file:
            bare_name = veomni_weights._convert_weight_key(raw_name, model)
            if checkpoint_converter_should_skip_without_loading(converter, bare_name):
                continue
            if not _converter_transforms(bare_name):
                continue
            if callable(fused_mxfp8_target_fn):
                mxfp8_info = fused_mxfp8_target_fn(bare_name)
                if mxfp8_info is not None:
                    dest_bare, role, should_deinterleave = mxfp8_info
                    fused_name = _apply_peft_override(dest_bare)
                    if fused_name not in param_shapes:
                        unbuilt_expert_keys.add(raw_name)
                        continue
                    entry = mxfp8_pairs.setdefault(
                        fused_name,
                        {
                            "weight": None,
                            "scale": None,
                            "amax": None,
                            "outer_scale_denominator": None,
                            "deinterleave": bool(should_deinterleave),
                        },
                    )
                    entry[role] = raw_name
                    entry["deinterleave"] = bool(should_deinterleave)
                    continue
            if callable(resolve_direct_target_fn) and resolve_direct_target_fn(bare_name) is not None:
                continue
            target = checkpoint_converter_fused_expert_target(converter, bare_name)
            if target is None:
                if supports_expert_streaming:
                    continue
                raise NotImplementedError(
                    f"ep_sharded_stream_load: checkpoint-tensor converter "
                    f"{type(converter).__name__} needs a non-dim0-zero-pad transform for key "
                    f"'{bare_name}' and cannot stream it per expert. Per-rank slice streaming "
                    f"cannot reconstruct the whole tensor set from a single shard, so this "
                    f"model/checkpoint combination is unsupported. Either save the checkpoint "
                    f"in the model's fused expert layout, or disable model.ep_sharded_stream_load "
                    f"to use the whole-tensor loader (broadcast or every-rank-read)."
                )
            fused_name = _apply_peft_override(target[0])
            if fused_name not in param_shapes:
                unbuilt_expert_keys.add(raw_name)
                continue
            if fused_name not in expert_plans:
                plan = _build_expert_target_plan(fused_name, target[0])
                expert_plans[fused_name] = plan
                num_experts_by_target[fused_name] = plan.num_experts
                if plan.mode == "shard1_local":
                    dim1_accumulators[fused_name] = _Dim1SlicedPerExpertAccumulator(
                        plan, model_name=getattr(converter, "model_name", "MoE")
                    )
                else:
                    expert_ranges.setdefault((plan.expert_start, plan.expert_count), fused_name)
            counts = expert_key_counts.setdefault(fused_name, {})
            counts[target[1]] = counts.get(target[1], 0) + 1

        for fused_name, entry in mxfp8_pairs.items():
            w_raw = entry["weight"]
            s_raw = entry["scale"]
            amax_raw = entry.get("amax")
            denom_raw = entry.get("outer_scale_denominator")
            if w_raw is None:
                raise RuntimeError(
                    f"ep_sharded_stream_load: quantized expert companion key '{s_raw or amax_raw or denom_raw}' "
                    f"for '{fused_name}' has no companion weight key."
                )
            mxfp8_plans_by_weight_raw[w_raw] = _build_mxfp8_expert_plan(
                fused_name,
                w_raw,
                s_raw,
                bool(entry["deinterleave"]),
                amax_raw=amax_raw,
                outer_scale_denom_raw=denom_raw,
            )
            for comp_raw in (s_raw, amax_raw, denom_raw):
                if comp_raw is not None:
                    mxfp8_scale_raw_keys.add(comp_raw)

        for fused_name, counts in expert_key_counts.items():
            expected = set(range(num_experts_by_target[fused_name]))
            problems = []
            if expected - counts.keys():
                problems.append(f"missing per-expert keys for experts {sorted(expected - counts.keys())}")
            if counts.keys() - expected:
                problems.append(f"unexpected experts {sorted(counts.keys() - expected)}")
            full = max(counts.values())
            short = sorted(e for e, n in counts.items() if n < full)
            if short:
                problems.append(f"experts {short} have fewer than {full} source keys")
            if problems:
                raise RuntimeError(
                    f"ep_sharded_stream_load: incomplete checkpoint detected for '{fused_name}' "
                    f"({len(expected)} experts): " + "; ".join(problems) + "."
                )

        for rng in expert_ranges:
            expert_converters[rng] = converter.for_expert_range(*rng)

    model.to_empty(device=init_device)
    dtensor_to_cpu = init_device == "cpu"
    params_by_name = dict(model.named_parameters())

    keys_by_file: dict[str, list[str]] = {}
    for key, fname in key_to_file.items():
        keys_by_file.setdefault(fname, []).append(key)

    n_ep = n_dense = n_buf = n_skipped = n_expert_reads = n_remote_experts = 0
    bytes_read = 0
    converter_has_tensor_hook = converter is not None and callable(getattr(converter, "can_handle_tensor", None))

    # Build deterministic per-shard read plan BEFORE opening any shard file so
    # shards with zero needed keys are skipped without ever calling safe_open().
    plan_by_file: dict[str, list[_ReadSpec]] = {}
    empty_dense_params: list[str] = []
    planned_direct_params: set[str] = set()
    unexpected_keys: list[str] = []

    for fname in sorted(keys_by_file):
        file_specs: list[_ReadSpec] = []
        for raw_name in keys_by_file[fname]:
            bare_name = veomni_weights._convert_weight_key(raw_name, model)
            name = _apply_peft_override(bare_name)
            if checkpoint_converter_should_skip_without_loading(converter, bare_name):
                checkpoint_converter_record_skip_without_loading(converter, bare_name)
                n_skipped += 1
                continue
            if raw_name in unbuilt_expert_keys:
                unexpected_keys.append(name)
                continue
            if raw_name in mxfp8_scale_raw_keys:
                continue
            if raw_name in mxfp8_plans_by_weight_raw:
                mplan = mxfp8_plans_by_weight_raw[raw_name]
                file_specs.append(
                    _ReadSpec(
                        kind="ep_mxfp8_local",
                        raw_name=raw_name,
                        bare_name=bare_name,
                        dest_name=mplan.fused_name,
                        mxfp8_plan=mplan,
                        scale_file_path=(
                            file_to_path[mplan.scale_file] if mplan.scale_file is not None else None
                        ),
                        amax_file_path=(
                            file_to_path[mplan.amax_file] if mplan.amax_file is not None else None
                        ),
                        outer_scale_denom_file_path=(
                            file_to_path[mplan.outer_scale_denom_file]
                            if mplan.outer_scale_denom_file is not None
                            else None
                        ),
                    )
                )
                planned_direct_params.add(mplan.fused_name)
                continue

            direct_target = (
                resolve_direct_target_fn(bare_name) if callable(resolve_direct_target_fn) else None
            )
            if direct_target is not None:
                direct_dest_bare, direct_max_dim0 = direct_target
                direct_dest = _apply_peft_override(direct_dest_bare)
                if direct_dest in buffer_dict:
                    file_specs.append(
                        _ReadSpec(
                            kind="buffer",
                            raw_name=raw_name,
                            bare_name=bare_name,
                            dest_name=direct_dest,
                        )
                    )
                    continue
                if direct_dest not in parameter_names_to_load or direct_dest in planned_direct_params:
                    unexpected_keys.append(direct_dest)
                    continue
                if parallel_plan._get_shard_parameter_groupname(direct_dest) is None:
                    parameter = params_by_name[direct_dest]
                    dt_plan = None if converter_has_tensor_hook else _resolve_dtensor_shard_plan(parameter)
                    if dt_plan is not None:
                        if any(sz == 0 for sz in dt_plan.local_shape):
                            empty_dense_params.append(direct_dest)
                        else:
                            file_specs.append(
                                _ReadSpec(
                                    kind="dense_local",
                                    raw_name=raw_name,
                                    bare_name=bare_name,
                                    dest_name=direct_dest,
                                    expected_dim0=int(direct_max_dim0 or 0),
                                    dt_plan=dt_plan,
                                )
                            )
                        planned_direct_params.add(direct_dest)
                        continue
                    file_specs.append(
                        _ReadSpec(
                            kind="whole_convert",
                            raw_name=raw_name,
                            bare_name=bare_name,
                            dest_name=direct_dest,
                        )
                    )
                    planned_direct_params.add(direct_dest)
                    continue

            expert_target = (
                checkpoint_converter_fused_expert_target(converter, bare_name)
                if (expert_converters or dim1_accumulators)
                else None
            )
            if expert_target is not None:
                target_fused_name = _apply_peft_override(expert_target[0])
                ep_plan = expert_plans[target_fused_name]
                expert_id = expert_target[1]
                if not ep_plan.expert_start <= expert_id < ep_plan.expert_start + ep_plan.expert_count:
                    n_remote_experts += 1
                    continue
                if ep_plan.mode == "shard1_local":
                    match = PER_EXPERT_SPLIT_TO_FUSED_PATTERN.match(bare_name)
                    if match is None:
                        raise RuntimeError(
                            f"ep_sharded_stream_load: unexpected per-expert key format '{bare_name}' "
                            f"for Shard(1) target '{target_fused_name}'."
                        )
                    proj_name = match.group(3)
                    acc = dim1_accumulators[target_fused_name]
                    slice_info = acc.row_slice_for_proj(proj_name)
                    if slice_info is None:
                        n_remote_experts += 1
                        continue
                    r0, r1, exp_rows = slice_info
                    file_specs.append(
                        _ReadSpec(
                            kind="expert_dim1",
                            raw_name=raw_name,
                            bare_name=bare_name,
                            dest_name=target_fused_name,
                            proj_name=proj_name,
                            expert_id=expert_id,
                            row_slice=(r0, r1),
                            expected_dim0=exp_rows,
                        )
                    )
                else:
                    file_specs.append(
                        _ReadSpec(
                            kind="expert_full",
                            raw_name=raw_name,
                            bare_name=bare_name,
                            dest_name=target_fused_name,
                        )
                    )
                continue

            if _converter_transforms(bare_name):
                file_specs.append(
                    _ReadSpec(
                        kind="whole_convert",
                        raw_name=raw_name,
                        bare_name=bare_name,
                        dest_name=name,
                    )
                )
                continue

            if name in buffer_dict:
                file_specs.append(
                    _ReadSpec(
                        kind="buffer",
                        raw_name=raw_name,
                        bare_name=bare_name,
                        dest_name=name,
                    )
                )
                continue

            if name not in parameter_names_to_load or name in planned_direct_params:
                unexpected_keys.append(name)
                continue

            shard_group = parallel_plan._get_shard_parameter_groupname(name)
            if shard_group is not None:
                zero_pad = checkpoint_converter_is_dim0_zero_pad(converter, bare_name)
                if _converter_transforms(bare_name):
                    raise NotImplementedError(
                        f"ep_sharded_stream_load: converter applies a non-dim0-zero-pad "
                        f"transform to ExtraParallel key '{name}'."
                    )
                spec_info = getattr(model, "_fqn2spec_info", {}).get(name)
                if spec_info is not None and spec_info.persistent_fsdp_shard_dim is not None:
                    parameter = params_by_name[name]
                    if not isinstance(parameter, DTensor):
                        raise RuntimeError(
                            f"Persistent ExtraParallel parameter {name!r} must remain a DTensor during loading."
                        )
                    file_specs.append(
                        _ReadSpec(
                            kind="ep_persistent",
                            raw_name=raw_name,
                            bare_name=bare_name,
                            dest_name=name,
                            zero_pad=zero_pad,
                            persistent_param=parameter,
                        )
                    )
                else:
                    parameter = params_by_name[name]
                    dt_plan = _resolve_dtensor_shard_plan(parameter)
                    target0 = param_shapes[name][0]
                    ep_in_mesh = dt_plan is not None and shard_group in dt_plan.mesh_dim_names
                    if ep_in_mesh:
                        para_rank, expected_full0 = 0, target0
                    else:
                        _, para_rank, expected_full0 = veomni_weights._ep_dim0_slice_meta(
                            parallel_state, shard_group, target0
                        )
                    can_direct_ep = (
                        dt_plan is not None
                        and all(sz > 0 for sz in dt_plan.local_shape)
                        and (dt_plan.dim_even[0] or 0 not in dt_plan.sharded_dims)
                    )
                    if can_direct_ep:
                        file_specs.append(
                            _ReadSpec(
                                kind="ep_direct_local",
                                raw_name=raw_name,
                                bare_name=bare_name,
                                dest_name=name,
                                zero_pad=zero_pad,
                                ep_target0=target0,
                                ep_para_rank=para_rank,
                                ep_expected_full0=expected_full0,
                                dt_plan=dt_plan,
                                ep_in_mesh=ep_in_mesh,
                            )
                        )
                    else:
                        file_specs.append(
                            _ReadSpec(
                                kind="ep_dim0",
                                raw_name=raw_name,
                                bare_name=bare_name,
                                dest_name=name,
                                zero_pad=zero_pad,
                                ep_target0=target0,
                                ep_para_rank=para_rank,
                                ep_expected_full0=expected_full0,
                            )
                        )
                planned_direct_params.add(name)
            else:
                if converter is not None and converter.can_handle(bare_name):
                    raise NotImplementedError(
                        f"ep_sharded_stream_load: converter handles non-ExtraParallel key '{name}'."
                    )
                parameter = params_by_name[name]
                dt_plan = None if converter_has_tensor_hook else _resolve_dtensor_shard_plan(parameter)
                if dt_plan is not None:
                    if any(sz == 0 for sz in dt_plan.local_shape):
                        empty_dense_params.append(name)
                    else:
                        file_specs.append(
                            _ReadSpec(
                                kind="dense_local",
                                raw_name=raw_name,
                                bare_name=bare_name,
                                dest_name=name,
                                dt_plan=dt_plan,
                            )
                        )
                else:
                    file_specs.append(
                        _ReadSpec(
                            kind="dense_full",
                            raw_name=raw_name,
                            bare_name=bare_name,
                            dest_name=name,
                        )
                    )
                planned_direct_params.add(name)

        if file_specs:
            plan_by_file[fname] = file_specs

    for name in empty_dense_params:
        if name in parameter_names_to_load:
            local_shape = tuple(params_by_name[name].to_local().shape)
            _dispatch_local_dtensor_shard(
                model, name, torch.empty(local_shape, dtype=params_by_name[name].dtype)
            )
            parameter_names_to_load.discard(name)
            n_dense += 1

    def _dispatch_whole_converted(converted: Any, source: str) -> None:
        nonlocal n_dense, n_buf
        dest = _apply_peft_override(converted.name)
        if parallel_plan._get_shard_parameter_groupname(dest) is not None:
            raise NotImplementedError(
                f"ep_sharded_stream_load: converter emitted ExtraParallel key '{dest}' from non-expert "
                f"source '{source}'. Per-expert keys must go through fused_expert_target / for_expert_range."
            )
        if dest in buffer_dict:
            buffer_dict[dest] = converted.tensor.clone()
            n_buf += 1
        elif dest in parameter_names_to_load:
            veomni_weights._dispatch_parameter(
                model, dest, converted.tensor, dtensor_factory, parallel_plan, dtensor_to_cpu
            )
            parameter_names_to_load.discard(dest)
            n_dense += 1
        else:
            unexpected_keys.append(dest)

    def _dispatch_loaded_items(loaded_items: list[tuple[_ReadSpec, Any]]) -> None:
        nonlocal n_ep, n_dense, n_buf, n_expert_reads, bytes_read
        for spec, payload in loaded_items:
            kind = spec.kind
            if kind == "ep_mxfp8_local":
                assert isinstance(payload, _Mxfp8SlicePayload)
                assert spec.mxfp8_plan is not None
                bytes_read += payload.raw_bytes
                target_param = params_by_name.get(spec.dest_name)
                compute_dev: Optional[torch.device] = None
                if target_param is not None:
                    local_t = target_param.to_local() if isinstance(target_param, DTensor) else target_param
                    if local_t.is_cuda:
                        compute_dev = local_t.device
                    elif torch.cuda.is_available() and torch.cuda.is_initialized():
                        compute_dev = torch.device("cuda", torch.cuda.current_device())
                dequant_fn = getattr(converter, "dequantize_mxfp8_slice", None)
                if not callable(dequant_fn):
                    raise RuntimeError(
                        f"ep_sharded_stream_load: converter {type(converter).__name__} declared "
                        "fused_mxfp8_expert_target without dequantize_mxfp8_slice."
                    )
                if payload.amax is not None or payload.outer_scale_denominator is not None:
                    deq_parts = [
                        dequant_fn(
                            w_seg,
                            s_seg,
                            weight_amax=payload.amax,
                            outer_scale_denominator=payload.outer_scale_denominator,
                            deinterleave_dim1=seg_deint,
                            compute_device=compute_dev,
                        )
                        for w_seg, s_seg, seg_deint in payload.segments
                    ]
                else:
                    deq_parts = [
                        dequant_fn(w_seg, s_seg, deinterleave_dim1=seg_deint, compute_device=compute_dev)
                        for w_seg, s_seg, seg_deint in payload.segments
                    ]
                fused_tensor = deq_parts[0] if len(deq_parts) == 1 else torch.cat(deq_parts, dim=1)
                mplan = spec.mxfp8_plan
                if tuple(fused_tensor.shape) != mplan.expected_local_shape:
                    raise RuntimeError(
                        f"ep_sharded_stream_load: MXFP8 expert slice {spec.dest_name} has shape "
                        f"{tuple(fused_tensor.shape)}, expected {mplan.expected_local_shape}."
                    )
                if mplan.dispatch_as_local_shard:
                    _dispatch_local_dtensor_shard(model, spec.dest_name, fused_tensor)
                else:
                    veomni_weights._dispatch_parameter(
                        model, spec.dest_name, fused_tensor, dtensor_factory, None, dtensor_to_cpu
                    )
                parameter_names_to_load.discard(spec.dest_name)
                n_ep += 1
                continue

            tensor = payload
            bytes_read += tensor.numel() * tensor.element_size()
            if kind == "expert_full":
                ep_plan = expert_plans[spec.dest_name]
                expert_converter = expert_converters[(ep_plan.expert_start, ep_plan.expert_count)]
                converted = expert_converter.convert(spec.bare_name, tensor)
                n_expert_reads += 1
                if converted is not None:
                    fused_name = _apply_peft_override(converted.name)
                    if fused_name not in parameter_names_to_load:
                        raise RuntimeError(
                            f"ep_sharded_stream_load: converter emitted '{fused_name}', which is not a "
                            "parameter left to load."
                        )
                    target_plan = expert_plans[fused_name]
                    if tuple(converted.tensor.shape) != target_plan.expected_shape:
                        raise RuntimeError(
                            f"ep_sharded_stream_load: converter emitted {fused_name} with shape "
                            f"{tuple(converted.tensor.shape)}, expected {target_plan.expected_shape}."
                        )
                    if target_plan.dispatch_as_local_shard:
                        _dispatch_local_dtensor_shard(model, fused_name, converted.tensor)
                    else:
                        veomni_weights._dispatch_parameter(
                            model, fused_name, converted.tensor, dtensor_factory, None, dtensor_to_cpu
                        )
                    parameter_names_to_load.discard(fused_name)
                    n_ep += 1
            elif kind == "expert_dim1":
                acc = dim1_accumulators[spec.dest_name]
                fused_local = acc.add(spec.raw_name, spec.proj_name, spec.expert_id, tensor)
                n_expert_reads += 1
                if fused_local is not None:
                    fused_name = spec.dest_name
                    if fused_name not in parameter_names_to_load:
                        raise RuntimeError(
                            f"ep_sharded_stream_load: converter emitted '{fused_name}', which is not a "
                            "parameter left to load."
                        )
                    target_plan = expert_plans[fused_name]
                    if tuple(fused_local.shape) != target_plan.expected_shape:
                        raise RuntimeError(
                            f"ep_sharded_stream_load: converter emitted {fused_name} with shape "
                            f"{tuple(fused_local.shape)}, expected {target_plan.expected_shape}."
                        )
                    _dispatch_local_dtensor_shard(model, fused_name, fused_local)
                    parameter_names_to_load.discard(fused_name)
                    n_ep += 1
            elif kind == "whole_convert":
                converted = maybe_convert_checkpoint_tensor(spec.bare_name, tensor, converter)
                if converted is not None:
                    _dispatch_whole_converted(converted, spec.bare_name)
            elif kind == "buffer":
                buffer_dict[spec.dest_name] = tensor.clone()
                n_buf += 1
            elif kind == "dense_local":
                _dispatch_local_dtensor_shard(model, spec.dest_name, tensor)
                parameter_names_to_load.discard(spec.dest_name)
                n_dense += 1
            elif kind == "dense_full":
                converted = maybe_convert_checkpoint_tensor(spec.bare_name, tensor, converter)
                if converted is not None:
                    _dispatch_whole_converted(converted, spec.bare_name)
            elif kind == "ep_direct_local":
                _dispatch_local_dtensor_shard(model, spec.dest_name, tensor)
                parameter_names_to_load.discard(spec.dest_name)
                n_ep += 1
            elif kind == "ep_persistent":
                _dispatch_local_dtensor_shard(model, spec.dest_name, tensor)
                parameter_names_to_load.discard(spec.dest_name)
                n_ep += 1
            elif kind == "ep_dim0":
                veomni_weights._dispatch_parameter(
                    model, spec.dest_name, tensor, dtensor_factory, None, dtensor_to_cpu
                )
                parameter_names_to_load.discard(spec.dest_name)
                n_ep += 1

    needed_shards = sorted(plan_by_file)
    n_skipped_shards = len(keys_by_file) - len(needed_shards)
    disable_tqdm = parallel_state.local_rank > 0

    if len(needed_shards) == 1:
        fname = needed_shards[0]
        loaded_items = _read_shard_file(file_to_path[fname], plan_by_file[fname])
        _dispatch_loaded_items(loaded_items)
        del loaded_items
        if not dtensor_to_cpu:
            veomni_weights.empty_cache()
    elif len(needed_shards) > 1:
        max_workers = min(_PREFETCH_MAX_WORKERS, len(needed_shards))
        max_in_flight = min(_PREFETCH_MAX_IN_FLIGHT, len(needed_shards))
        pending: deque[Future[list[tuple[_ReadSpec, torch.Tensor]]]] = deque()
        shard_iter = iter(needed_shards)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            try:
                for _ in range(max_in_flight):
                    next_fname = next(shard_iter, None)
                    if next_fname is None:
                        break
                    pending.append(
                        pool.submit(_read_shard_file, file_to_path[next_fname], plan_by_file[next_fname])
                    )

                for _ in tqdm(
                    range(len(needed_shards)),
                    desc="Streaming FSDP x EP-sharded checkpoint",
                    disable=disable_tqdm,
                ):
                    future = pending.popleft()
                    loaded_items = future.result()
                    next_fname = next(shard_iter, None)
                    if next_fname is not None:
                        pending.append(
                            pool.submit(
                                _read_shard_file, file_to_path[next_fname], plan_by_file[next_fname]
                            )
                        )
                    _dispatch_loaded_items(loaded_items)
                    del loaded_items
                    if not dtensor_to_cpu:
                        veomni_weights.empty_cache()
            except Exception:
                for pending_future in pending:
                    pending_future.cancel()
                raise

    if (
        dtensor_to_cpu
        and str(init_device) != "cpu"
        and torch.cuda.is_available()
        and torch.cuda.is_initialized()
    ):
        veomni_weights.empty_cache()

    if converter is not None:
        finalized = converter.finalize()
        if finalized and not supports_expert_streaming:
            raise NotImplementedError(
                "ep_sharded_stream_load cannot dispatch converter outputs produced only at finalize time."
            )
        for result in finalized:
            _dispatch_whole_converted(result, result.name)

    for expert_converter in expert_converters.values():
        for result in expert_converter.finalize():
            dest = _apply_peft_override(result.name)
            if dest in parameter_names_to_load or dest in buffer_dict:
                raise NotImplementedError(
                    f"ep_sharded_stream_load: expert-range converter emitted '{dest}' at finalize time; "
                    "rank-local finalize outputs cannot be dispatched."
                )
            unexpected_keys.append(dest)

    for acc in dim1_accumulators.values():
        acc.finalize()

    if unexpected_keys:
        sample = ", ".join(unexpected_keys[:4])
        suffix = f" (+{len(unexpected_keys) - 4} more)" if len(unexpected_keys) > 4 else ""
        veomni_weights.logger.info_rank0(
            f"ep_sharded_stream_load: ignored {len(unexpected_keys)} unexpected state-dict "
            f"keys (e.g. {sample}{suffix})."
        )

    veomni_weights.logger.info_rank0(
        f"ep_sharded_stream_load (fast FSDP x EP): opened {len(needed_shards)}/{len(keys_by_file)} shards "
        f"(skipped {n_skipped_shards} empty shards), read {bytes_read / (1024**2):.1f} MiB/rank across "
        f"{n_ep} ExtraParallel-sliced, {n_dense} dense, {n_buf} buffer tensors/rank; "
        f"skipped {n_skipped} converter-declared tensors without reading; stacked {n_expert_reads} local "
        f"per-expert tensors and skipped {n_remote_experts} non-local/unneeded per-expert tensors without reading."
    )

    if is_peft_model and adapter_path:
        veomni_weights._stream_lora_adapter_ep_sharded(
            model,
            adapter_path,
            init_device,
            dtensor_factory,
            parallel_plan,
            parameter_names_to_load,
            param_shapes,
            parallel_state,
            dtensor_to_cpu,
        )

    veomni_weights.post_process_after_weight_loading(
        model, buffer_dict, parameter_names_to_load, dtensor_factory, dtensor_to_cpu=dtensor_to_cpu
    )

    fqn_to_index_mapping = kwargs.get("fqn_to_index_mapping")
    if fqn_to_index_mapping is not None:
        from veomni.models.checkpoint.convert import prepare_fqn_to_index_mapping_for_model

        prepare_fqn_to_index_mapping_for_model(model, fqn_to_index_mapping)

    if dtensor_to_cpu and file_to_path:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        try:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        except ValueError:
            local_rank = 0
        if local_rank == 0:
            evicted = _evict_checkpoint_page_cache(file_to_path.values())
            if evicted > 0:
                veomni_weights.logger.info_rank0(
                    f"ep_sharded_stream_load: evicted OS page cache for {evicted} checkpoint shard "
                    "files before CPU-offload optimizer allocation."
                )


load_model_weights_ep_sharded_fast._fast_ep_stream_load_patched = True  # type: ignore[attr-defined]


def install_veomni_fast_ep_stream_load() -> bool:
    """Idempotently patch VeOmni's ``load_model_weights_ep_sharded`` across all module bindings.

    Returns ``True`` if any VeOmni module binding was updated on this call,
    ``False`` if already active everywhere or if ``veomni`` is unavailable.
    """
    try:
        from veomni import models as veomni_models
        from veomni.distributed import torch_parallelize as veomni_tp
        from veomni.models import checkpoint as veomni_ckpt
        from veomni.models.checkpoint import weights as veomni_weights
    except Exception:
        return False

    current_weights_fn = getattr(veomni_weights, "load_model_weights_ep_sharded", None)
    if current_weights_fn is not None and not getattr(
        current_weights_fn, "_fast_ep_stream_load_patched", False
    ):
        load_model_weights_ep_sharded_fast._original_load_model_weights_ep_sharded = (  # type: ignore[attr-defined]
            current_weights_fn
        )

    updated = False
    for mod in (veomni_weights, veomni_ckpt, veomni_models, veomni_tp):
        if getattr(mod, "load_model_weights_ep_sharded", None) is not load_model_weights_ep_sharded_fast:
            mod.load_model_weights_ep_sharded = load_model_weights_ep_sharded_fast
            updated = True
    return updated


__all__ = [
    "install_veomni_fast_ep_stream_load",
    "load_model_weights_ep_sharded_fast",
]
