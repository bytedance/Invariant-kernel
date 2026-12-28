# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared PyTorch SymmetricMemory NVLink P2P pool, 3-slot ring, and reduction core.

Provides topology-invariant distributed communication building blocks shared by
``tp_tree.py`` and ``ep_all2all.py`` with zero ``tbik_nvshmem`` dependency:

1. :class:`SymmP2PPool`: Per-``(group_name, dev_idx, tag)`` weakref registry
   with lock-free ``(id(pg), dev_idx, tag)`` fast lookup, NCCL/NVLink P2P
   capability validation, sticky ``unsupported`` bit, CUDA Graph capture growth
   guard, quiesce-before-free reallocation, ``ptrs_dev`` (``int64[world_size]``),
   and ``peer_ptrs_8`` (``pad8`` peer views).
2. :class:`SymmSlotRing`: Reusable 3-slot staging layout (slots ``0, 1`` for
   1-barrier eager ping-pong; slot ``2`` for 2-barrier CUDA Graph isolation),
   256-byte slot alignment, bounded ``<= 40 MiB`` chunk-row sizing, and a
   capped tensor-view cache.
3. Shared primitives: :func:`p2p_sys_barrier` (per-CTA release/acquire system
   NVLink signal-pad barrier), :func:`canonical_bf16_tree_reduce`, and
   :func:`bounded_all_gather_fallback`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import array
import ctypes
import math
import os
from pathlib import Path
import secrets
import socket
import struct
import threading
from typing import Any, TypeVar
import weakref

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .arch import is_sm100
from .cute_aot_cache import load_or_compile_cute_aot

try:
    import torch.distributed._symmetric_memory as _symm_mem

    _HAS_SYMM_MEM = hasattr(_symm_mem, "empty") and hasattr(_symm_mem, "rendezvous")
except ImportError:  # pragma: no cover - optional on older torch builds
    _symm_mem = None  # type: ignore[assignment]
    _HAS_SYMM_MEM = False


def _is_cuda_nccl_backend(backend: object) -> bool:
    """Return True iff ``backend`` provides a CUDA NCCL communicator.

    Accepts both pure ``"nccl"`` and PyTorch hybrid backend strings such as
    VeRL's ``"cpu:gloo,cuda:nccl"`` (case-insensitive, whitespace-tolerant)
    while rejecting pure CPU/Gloo backends like ``"gloo"`` or ``"cpu:gloo"``.
    """
    raw = str(backend).strip().lower()
    if raw == "nccl":
        return True
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    return "cuda:nccl" in tokens


def _collective_all_ok(pg: Any, device: torch.device, local_ok: bool) -> bool:
    """Collective unanimity handshake via ``all_reduce(MIN)`` on an int32 ok-flag.

    Guarantees that if ANY rank in ``pg`` fails SymmetricMemory / hierarchical
    workspace initialization, EVERY rank observes ``False`` and falls back to
    NCCL together (preventing 1-rank fallback vs peer P2P/rail_pg deadlocks).
    """
    if not dist.is_available() or not dist.is_initialized() or pg is None:
        return bool(local_ok)
    try:
        backend = dist.get_backend(pg)
    except Exception:
        return bool(local_ok)
    flag_device = (
        device if (_is_cuda_nccl_backend(backend) and device.type == "cuda") else torch.device("cpu")
    )
    try:
        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=flag_device)
        dist.all_reduce(  # p2p-exempt: collective unanimity handshake during SymmMem init
            flag,
            op=dist.ReduceOp.MIN,
            group=pg,
        )
        return bool(int(flag.item()) == 1)  # host-sync-ok: one-time init unanimity check
    except Exception:
        return False


def _local_host_identity() -> bytes:
    """Return a stable node-identity token without reading environment variables."""
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        if boot_id:
            return boot_id.encode("utf-8")
    except OSError:
        pass
    return socket.gethostname().encode("utf-8")


def _is_intra_node_process_group(pg: Any, device: torch.device, world_size: int) -> bool:
    """Return True iff every rank in `pg` can safely share CUDA IPC / VMM / SymmMem."""
    get_backend = getattr(_symm_mem, "get_backend", None)
    if callable(get_backend):
        try:
            if get_backend(device) == "NVSHMEM":
                return True
        except Exception:
            pass

    dev_cnt = int(torch.cuda.device_count())
    try:
        global_world_size = int(dist.get_world_size())
    except Exception:
        global_world_size = world_size

    # Fast-path only when all global ranks fit on this process's visible GPUs.
    # Note: Ray assigns `CUDA_VISIBLE_DEVICES=<1 GPU>` per WorkerDict so
    # `dev_cnt == 1 < world_size == 8`; never reject early on `world_size > dev_cnt`
    # — always verify intra-node locality via the PG TCPStore host identity check.
    if dev_cnt <= 0 or (global_world_size <= dev_cnt and world_size <= dev_cnt):
        return True

    c10d_mod = getattr(dist, "distributed_c10d", None)
    get_store = getattr(c10d_mod, "_get_process_group_store", None) if c10d_mod is not None else None
    if not callable(get_store):
        return False
    try:
        store = get_store(pg)
    except Exception:
        store = None
    if store is None:
        return False

    try:
        pg_rank = int(dist.get_rank(pg))
        global_ranks = [int(dist.get_global_rank(pg, r)) for r in range(world_size)]
    except Exception:
        return False

    if not (0 <= pg_rank < len(global_ranks)):
        return False
    my_global_rank = global_ranks[pg_rank]
    my_host_id = _local_host_identity()
    try:
        store.set(f"invrl_symm_host_id/{my_global_rank}", my_host_id)
        host_ids: set[bytes] = set()
        for gr in global_ranks:
            raw = store.get(f"invrl_symm_host_id/{gr}")
            host_ids.add(raw.encode("utf-8") if isinstance(raw, str) else bytes(raw))
    except Exception:
        return False
    return len(host_ids) == 1 and b"" not in host_ids


# ---------------------------------------------------------------------------
# CUDA Driver VMM POSIX-FD Peer Pool (Ray single-GPU CUDA_VISIBLE_DEVICES)
# ---------------------------------------------------------------------------

_VMM_HANDLE_TYPE_POSIX_FD: int = 0x1
_VMM_ATTR_VMM_SUPPORTED: int = 102
_VMM_ATTR_POSIX_FD_SUPPORTED: int = 103
_VMM_ALLOC_TYPE_PINNED: int = 1
_VMM_LOC_TYPE_DEVICE: int = 1
_VMM_ACCESS_PROT_RW: int = 3
_VMM_SIG_BYTES: int = 4096
_VMM_BARRIER_CHANNELS: int = 32
_VMM_SOCK_TIMEOUT_S: float = 30.0
_LIBCUDA_LOCK = threading.Lock()
_LIBCUDA_HANDLE: Any = None


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location_type", ctypes.c_int),
        ("location_id", ctypes.c_int),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_ubyte * 64),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("location_type", ctypes.c_int),
        ("location_id", ctypes.c_int),
        ("flags", ctypes.c_int),
    ]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


_PYCAPSULE_NEW: Any = None


def _get_libcuda() -> Any:
    global _LIBCUDA_HANDLE
    if _LIBCUDA_HANDLE is not None:
        return _LIBCUDA_HANDLE
    with _LIBCUDA_LOCK:
        if _LIBCUDA_HANDLE is not None:
            return _LIBCUDA_HANDLE
        lib = ctypes.CDLL("libcuda.so.1")
        _LIBCUDA_HANDLE = lib
        return lib


def _wrap_cuda_va_as_u8_tensor(
    va: int,
    nbytes: int,
    dev_idx: int,
    pin_store: list[Any],
) -> torch.Tensor:
    """Zero-copy wrap a CUDA virtual address as a 1D ``uint8`` tensor via DLPack.

    Uses a NULL DLPack deleter (lifetime is owned by ``_PosixVmmSymmHandle`` via
    ``pin_store``) so interpreter teardown never invokes a Python callback from C++.
    """
    global _PYCAPSULE_NEW
    if _PYCAPSULE_NEW is None:
        fn = ctypes.pythonapi.PyCapsule_New
        fn.restype = ctypes.py_object
        fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        _PYCAPSULE_NEW = fn

    shape_arr = (ctypes.c_int64 * 1)(int(nbytes))
    stride_arr = (ctypes.c_int64 * 1)(1)
    mt = _DLManagedTensor()
    mt.dl_tensor.data = ctypes.c_void_p(int(va))
    mt.dl_tensor.device = _DLDevice(2, int(dev_idx))  # kDLCUDA = 2
    mt.dl_tensor.ndim = 1
    mt.dl_tensor.dtype = _DLDataType(1, 8, 1)  # kDLUInt = 1, 8-bit, 1 lane
    mt.dl_tensor.shape = shape_arr
    mt.dl_tensor.strides = stride_arr
    mt.dl_tensor.byte_offset = 0
    mt.manager_ctx = None
    mt.deleter = None
    pin_store.append((mt, shape_arr, stride_arr))
    cap = _PYCAPSULE_NEW(ctypes.byref(mt), b"dltensor", None)

    class _DlpackHolder:
        def __dlpack__(self, stream: Any = None) -> Any:
            del stream
            return cap

        def __dlpack_device__(self) -> tuple[int, int]:
            return (2, int(dev_idx))

    return torch.from_dlpack(_DlpackHolder())


@triton.jit
def _vmm_p2p_barrier_kernel(
    sig_ptrs_ptr,
    channel,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
) -> None:
    """Single-CTA system-scope NVLink P2P release/acquire barrier over VMM signal pads."""
    base_off = (channel & 31) * 8
    for peer in tl.static_range(0, WORLD_SIZE):
        if peer != RANK:
            peer_addr = tl.load(sig_ptrs_ptr + peer).to(tl.pointer_type(tl.int32))
            tl.atomic_add(peer_addr + base_off + RANK, 1, sem="release", scope="sys")
    my_addr = tl.load(sig_ptrs_ptr + RANK).to(tl.pointer_type(tl.int32))
    for peer in tl.static_range(0, WORLD_SIZE):
        if peer != RANK:
            while tl.load(my_addr + base_off + peer, volatile=True) == 0:
                pass
    tl.debug_barrier()
    for peer in tl.static_range(0, WORLD_SIZE):
        if peer != RANK:
            tl.atomic_add(my_addr + base_off + peer, -1, sem="acquire", scope="sys")


def _exchange_vmm_fds_star(
    store: Any,
    sess_key: str,
    rank: int,
    world_size: int,
    local_fd: int,
) -> list[int] | None:
    """Exchange ``world_size`` POSIX VMM FDs across intra-node ranks via abstract Unix socket."""
    fd_item_size = array.array("i").itemsize
    if rank == 0:
        sock_token = secrets.token_hex(8)
        sock_name = f"\0invrl_vmm_{os.getpid()}_{sock_token}"
        srv: socket.socket | None = None
        conns: dict[int, socket.socket] = {}
        peer_fds: list[int] = [-1] * world_size
        peer_fds[0] = local_fd
        published_sock = False
        try:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.settimeout(_VMM_SOCK_TIMEOUT_S)
            srv.bind(sock_name)
            srv.listen(world_size)
            store.set(f"{sess_key}/sock", sock_token.encode("utf-8"))
            published_sock = True
            for _ in range(world_size - 1):
                conn, _ = srv.accept()
                conn.settimeout(_VMM_SOCK_TIMEOUT_S)
                msg, anc, _, _ = conn.recvmsg(4, socket.CMSG_SPACE(fd_item_size))
                if len(msg) != 4 or not anc:
                    conn.close()
                    raise OSError("missing rank or SCM_RIGHTS fd from peer")
                peer_r = struct.unpack("<I", msg)[0]
                fds_in = array.array("i")
                for cmsg_level, cmsg_type, cmsg_data in anc:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                        fds_in.frombytes(
                            cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fd_item_size)]
                        )
                if not (1 <= peer_r < world_size) or len(fds_in) != 1 or peer_fds[peer_r] >= 0:
                    for fd in fds_in:
                        os.close(fd)
                    conn.close()
                    raise OSError(f"invalid peer rank/fd: rank={peer_r}")
                peer_fds[peer_r] = int(fds_in[0])
                conns[peer_r] = conn

            if any(fd < 0 for fd in peer_fds):
                raise OSError("incomplete peer VMM FD table")
            fd_payload = array.array("i", peer_fds)
            for peer_r, conn in conns.items():
                conn.sendmsg(
                    [struct.pack("<I", world_size)],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fd_payload)],
                )
            # Wait briefly for peer receipt before closing so kernel SCM_RIGHTS delivery finishes.
            for conn in conns.values():
                conn.recv(1)
                conn.close()
            conns.clear()
            return peer_fds
        except Exception:
            if not published_sock:
                try:
                    store.set(f"{sess_key}/sock", b"")
                except Exception:
                    pass
            for conn in conns.values():
                try:
                    conn.close()
                except OSError:
                    pass
            for r_i in range(1, world_size):
                if peer_fds[r_i] >= 0:
                    try:
                        os.close(peer_fds[r_i])
                    except OSError:
                        pass
            return None
        finally:
            if srv is not None:
                try:
                    srv.close()
                except OSError:
                    pass

    cli: socket.socket | None = None
    try:
        raw_tok = store.get(f"{sess_key}/sock")
        if not raw_tok:
            return None
        sock_token = raw_tok.decode("utf-8") if isinstance(raw_tok, bytes) else str(raw_tok)
        if not sock_token:
            return None
        r0_pid_raw = store.get(f"{sess_key}/r0_pid")
        r0_pid = int(r0_pid_raw.decode("utf-8") if isinstance(r0_pid_raw, bytes) else str(r0_pid_raw))
        sock_name = f"\0invrl_vmm_{r0_pid}_{sock_token}"
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cli.settimeout(_VMM_SOCK_TIMEOUT_S)
        cli.connect(sock_name)
        cli.sendmsg(
            [struct.pack("<I", rank)],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [local_fd]))],
        )
        msg, anc, _, _ = cli.recvmsg(4, socket.CMSG_SPACE(world_size * fd_item_size))
        fds_out = array.array("i")
        for cmsg_level, cmsg_type, cmsg_data in anc:
            if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                fds_out.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fd_item_size)])
        cli.sendall(b"\x01")
        cli.close()
        cli = None
        if len(msg) != 4 or struct.unpack("<I", msg)[0] != world_size or len(fds_out) != world_size:
            for fd in fds_out:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return None
        return [int(fd) for fd in fds_out]
    except Exception:
        if cli is not None:
            try:
                cli.close()
            except OSError:
                pass
        return None


class _PosixVmmSymmHandle:
    """CUDA Driver VMM POSIX-FD symmetric P2P handle for Ray single-GPU ``CUDA_VISIBLE_DEVICES``.

    PyTorch's ``CUDASymmetricMemoryAllocator::rendezvous`` rejects intra-node groups
    when per-worker ``CUDA_VISIBLE_DEVICES=<1 GPU>`` causes every rank to report
    logical ``device_idx == 0`` ("overlapping devices"). Standard CUDA Driver VMM
    ``CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`` maps the exact same NVLink P2P
    physical pages (matching NCCL ``P2P/CUMEM``) with 0 extra HBM overhead and an
    on-device 32-channel NVLink system-scope atomic barrier.
    """

    def __init__(
        self,
        *,
        libcuda: Any,
        device: torch.device,
        rank: int,
        world_size: int,
        alloc_bytes: int,
        vmm_bytes: int,
        sig_offset: int,
        handles: list[int],
        vas: list[int],
        peer_u8: tuple[torch.Tensor, ...],
        dlpack_pins: list[Any],
    ) -> None:
        self._libcuda = libcuda
        self.device = device
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.alloc_bytes = int(alloc_bytes)
        self.vmm_bytes = int(vmm_bytes)
        self.sig_offset = int(sig_offset)
        self._handles = list(handles)
        self._vas = list(vas)
        self._peer_u8 = peer_u8
        self._dlpack_pins = dlpack_pins
        self.buffer_ptrs: list[int] = list(vas)
        self.signal_pad_ptrs: list[int] = [int(v) + int(sig_offset) for v in vas]
        self._sig_ptrs_dev = torch.tensor(
            self.signal_pad_ptrs, dtype=torch.int64, device=device
        )
        self._closed = False

    def get_buffer(
        self,
        peer_rank: int,
        shape: Sequence[int],
        dtype: torch.dtype,
        storage_offset: int = 0,
    ) -> torch.Tensor:
        t_u8 = self._peer_u8[int(peer_rank)]
        elem_size = int(torch.empty((), dtype=dtype).element_size())
        numel = math.prod(int(d) for d in shape) if shape else 1
        byte_off = int(storage_offset) * elem_size
        byte_len = numel * elem_size
        return t_u8[byte_off : byte_off + byte_len].view(dtype).view(tuple(int(d) for d in shape))

    def barrier(self, channel: int = 0) -> None:
        ch = int(channel) & (_VMM_BARRIER_CHANNELS - 1)
        with torch.cuda.device(self.device):
            _vmm_p2p_barrier_kernel[(1,)](
                self._sig_ptrs_dev,
                ch,
                RANK=self.rank,
                WORLD_SIZE=self.world_size,
                num_warps=1,
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        lib = self._libcuda
        self._peer_u8 = ()
        try:
            with torch.cuda.device(self.device):
                for va in self._vas:
                    if va:
                        try:
                            lib.cuMemUnmap(ctypes.c_uint64(va), ctypes.c_size_t(self.vmm_bytes))
                        except Exception:
                            pass
                        try:
                            lib.cuMemAddressFree(ctypes.c_uint64(va), ctypes.c_size_t(self.vmm_bytes))
                        except Exception:
                            pass
                for h in self._handles:
                    if h:
                        try:
                            lib.cuMemRelease(ctypes.c_uint64(h))
                        except Exception:
                            pass
        except Exception:
            pass
        finally:
            self._vas.clear()
            self._handles.clear()
            self._dlpack_pins.clear()

    @classmethod
    def create(
        cls,
        pg: Any,
        device: torch.device,
        alloc_bytes: int,
        world_size: int,
        *,
        group_key: str,
        tag: str,
        generation: int,
    ) -> tuple["_PosixVmmSymmHandle | None", torch.Tensor | None]:
        """Collectively allocate & map VMM POSIX-FD symmetric memory across ``pg``."""
        if world_size <= 1 or world_size > 8 or device.type != "cuda":
            return None, None
        dev_idx = _resolve_dev_idx(device)

        c10d_mod = getattr(dist, "distributed_c10d", None)
        get_store = getattr(c10d_mod, "_get_process_group_store", None) if c10d_mod is not None else None
        store = None
        if callable(get_store):
            try:
                store = get_store(pg)
            except Exception:
                store = None
        try:
            rank = int(dist.get_rank(pg))
            global_ranks = [int(dist.get_global_rank(pg, r)) for r in range(world_size)]
        except Exception:
            rank = -1
            global_ranks = []

        # Phase 1: Verify libcuda POSIX-FD support + same host + distinct physical GPU UUIDs.
        lib: Any = None
        local_ok = False
        my_uuid = b""
        gran_bytes = 2 * 1024 * 1024
        if store is not None and 0 <= rank < world_size and len(global_ranks) == world_size:
            try:
                with torch.cuda.device(device):
                    # Ensure primary CUDA driver context is initialized on this device.
                    torch.cuda.current_stream(device)
                    lib = _get_libcuda()
                    vmm_sup = ctypes.c_int(0)
                    rc_vmm = int(
                        lib.cuDeviceGetAttribute(
                            ctypes.byref(vmm_sup), _VMM_ATTR_VMM_SUPPORTED, int(dev_idx)
                        )
                    )
                    fd_sup = ctypes.c_int(0)
                    rc_attr = int(
                        lib.cuDeviceGetAttribute(
                            ctypes.byref(fd_sup), _VMM_ATTR_POSIX_FD_SUPPORTED, int(dev_idx)
                        )
                    )
                    uuid_buf = (ctypes.c_ubyte * 16)()
                    rc_uuid = int(lib.cuDeviceGetUuid(ctypes.byref(uuid_buf), int(dev_idx)))
                    if (
                        rc_vmm == 0
                        and vmm_sup.value == 1
                        and rc_attr == 0
                        and fd_sup.value == 1
                        and rc_uuid == 0
                    ):
                        my_uuid = bytes(uuid_buf)
                        prop_q = _CUmemAllocationProp(
                            type=_VMM_ALLOC_TYPE_PINNED,
                            requestedHandleTypes=_VMM_HANDLE_TYPE_POSIX_FD,
                            location_type=_VMM_LOC_TYPE_DEVICE,
                            location_id=int(dev_idx),
                        )
                        gran = ctypes.c_size_t(0)
                        if (
                            int(
                                lib.cuMemGetAllocationGranularity(
                                    ctypes.byref(gran), ctypes.byref(prop_q), 0
                                )
                            )
                            == 0
                            and gran.value > 0
                        ):
                            gran_bytes = int(gran.value)
                            local_ok = True
            except Exception:
                local_ok = False

        if not _collective_all_ok(pg, device, local_ok):
            return None, None

        sess_key = (
            f"invrl_vmm/{min(global_ranks) if global_ranks else 0}/{group_key}/{tag}/{generation}"
        )
        host_uuid_ok = False
        if store is not None:
            try:
                my_host = _local_host_identity()
                if rank == 0:
                    store.set(f"{sess_key}/r0_pid", str(os.getpid()).encode("utf-8"))
                store.set(f"{sess_key}/dev/{rank}", my_host + b"|" + my_uuid)
                hosts: set[bytes] = set()
                uuids: set[bytes] = set()
                for r_i in range(world_size):
                    raw = store.get(f"{sess_key}/dev/{r_i}")
                    raw_b = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
                    h_part, sep, u_part = raw_b.partition(b"|")
                    if not sep or not h_part or len(u_part) != 16:
                        break
                    hosts.add(h_part)
                    uuids.add(u_part)
                else:
                    if len(hosts) == 1 and len(uuids) == world_size:
                        host_uuid_ok = True
            except Exception:
                host_uuid_ok = False

        if not _collective_all_ok(pg, device, host_uuid_ok):
            return None, None

        # Phase 2: Create local VMM physical allocation (payload + 4 KiB signal pad) & export FD.
        sig_offset = align_up(int(alloc_bytes), 4096)
        vmm_bytes = align_up(sig_offset + _VMM_SIG_BYTES, gran_bytes)
        local_hdl = ctypes.c_uint64(0)
        local_fd = ctypes.c_int(-1)
        alloc_ok = False
        try:
            with torch.cuda.device(device):
                prop = _CUmemAllocationProp(
                    type=_VMM_ALLOC_TYPE_PINNED,
                    requestedHandleTypes=_VMM_HANDLE_TYPE_POSIX_FD,
                    location_type=_VMM_LOC_TYPE_DEVICE,
                    location_id=int(dev_idx),
                )
                rc_c = int(
                    lib.cuMemCreate(
                        ctypes.byref(local_hdl),
                        ctypes.c_size_t(vmm_bytes),
                        ctypes.byref(prop),
                        ctypes.c_uint64(0),
                    )
                )
                if rc_c == 0 and local_hdl.value:
                    rc_e = int(
                        lib.cuMemExportToShareableHandle(
                            ctypes.byref(local_fd),
                            local_hdl,
                            _VMM_HANDLE_TYPE_POSIX_FD,
                            ctypes.c_uint64(0),
                        )
                    )
                    if rc_e == 0 and local_fd.value >= 0:
                        alloc_ok = True
        except Exception:
            alloc_ok = False

        if not _collective_all_ok(pg, device, alloc_ok):
            if local_fd.value >= 0:
                try:
                    os.close(local_fd.value)
                except OSError:
                    pass
            if local_hdl.value:
                try:
                    with torch.cuda.device(device):
                        lib.cuMemRelease(local_hdl)
                except Exception:
                    pass
            return None, None

        # Phase 3: Exchange POSIX FDs over local abstract Unix socket and map all peers RW.
        peer_fds: list[int] | None = None
        handles: list[int] = [0] * world_size
        vas: list[int] = [0] * world_size
        dlpack_pins: list[Any] = []
        peer_u8_list: list[torch.Tensor] = []
        map_ok = False
        try:
            peer_fds = _exchange_vmm_fds_star(store, sess_key, rank, world_size, int(local_fd.value))
            if peer_fds is not None and len(peer_fds) == world_size:
                with torch.cuda.device(device):
                    desc = _CUmemAccessDesc(
                        location_type=_VMM_LOC_TYPE_DEVICE,
                        location_id=int(dev_idx),
                        flags=_VMM_ACCESS_PROT_RW,
                    )
                    for r_i in range(world_size):
                        if r_i == rank:
                            h_val = int(local_hdl.value)
                        else:
                            imp_h = ctypes.c_uint64(0)
                            rc_i = int(
                                lib.cuMemImportFromShareableHandle(
                                    ctypes.byref(imp_h),
                                    ctypes.c_void_p(int(peer_fds[r_i])),
                                    _VMM_HANDLE_TYPE_POSIX_FD,
                                )
                            )
                            if rc_i != 0 or not imp_h.value:
                                raise RuntimeError(f"cuMemImportFromShareableHandle failed rc={rc_i}")
                            h_val = int(imp_h.value)
                        handles[r_i] = h_val
                        va = ctypes.c_uint64(0)
                        rc_r = int(
                            lib.cuMemAddressReserve(
                                ctypes.byref(va),
                                ctypes.c_size_t(vmm_bytes),
                                ctypes.c_size_t(gran_bytes),
                                ctypes.c_uint64(0),
                                ctypes.c_uint64(0),
                            )
                        )
                        if rc_r != 0 or not va.value:
                            raise RuntimeError(f"cuMemAddressReserve failed rc={rc_r}")
                        vas[r_i] = int(va.value)
                        rc_m = int(
                            lib.cuMemMap(
                                va,
                                ctypes.c_size_t(vmm_bytes),
                                ctypes.c_size_t(0),
                                ctypes.c_uint64(h_val),
                                ctypes.c_uint64(0),
                            )
                        )
                        if rc_m != 0:
                            raise RuntimeError(f"cuMemMap failed rc={rc_m}")
                        rc_a = int(
                            lib.cuMemSetAccess(
                                va, ctypes.c_size_t(vmm_bytes), ctypes.byref(desc), ctypes.c_size_t(1)
                            )
                        )
                        if rc_a != 0:
                            raise RuntimeError(f"cuMemSetAccess failed rc={rc_a}")

                    # Wrap full vmm_bytes temporarily to zero local payload + signal pad,
                    # then expose exact [alloc_bytes] peer_u8 views.
                    local_full = _wrap_cuda_va_as_u8_tensor(
                        vas[rank], vmm_bytes, dev_idx, dlpack_pins
                    )
                    local_full.zero_()
                    torch.cuda.current_stream(device).synchronize()
                    for r_i in range(world_size):
                        peer_u8_list.append(
                            _wrap_cuda_va_as_u8_tensor(
                                vas[r_i], int(alloc_bytes), dev_idx, dlpack_pins
                            )
                        )
                    map_ok = True
        except Exception:
            map_ok = False
        finally:
            # Close all exported/received POSIX FDs immediately after import/mapping.
            closed_fds: set[int] = set()
            if local_fd.value >= 0:
                try:
                    os.close(local_fd.value)
                except OSError:
                    pass
                closed_fds.add(int(local_fd.value))
            if peer_fds is not None:
                for fd in peer_fds:
                    if fd >= 0 and int(fd) not in closed_fds:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                        closed_fds.add(int(fd))

        if not _collective_all_ok(pg, device, map_ok):
            try:
                with torch.cuda.device(device):
                    for va in vas:
                        if va:
                            try:
                                lib.cuMemUnmap(ctypes.c_uint64(va), ctypes.c_size_t(vmm_bytes))
                            except Exception:
                                pass
                            try:
                                lib.cuMemAddressFree(ctypes.c_uint64(va), ctypes.c_size_t(vmm_bytes))
                            except Exception:
                                pass
                    for r_i, h in enumerate(handles):
                        if h and r_i != rank:
                            try:
                                lib.cuMemRelease(ctypes.c_uint64(h))
                            except Exception:
                                pass
                    if local_hdl.value:
                        try:
                            lib.cuMemRelease(local_hdl)
                        except Exception:
                            pass
            except Exception:
                pass
            return None, None

        vmm_hdl = cls(
            libcuda=lib,
            device=device,
            rank=rank,
            world_size=world_size,
            alloc_bytes=int(alloc_bytes),
            vmm_bytes=vmm_bytes,
            sig_offset=sig_offset,
            handles=handles,
            vas=vas,
            peer_u8=tuple(peer_u8_list),
            dlpack_pins=dlpack_pins,
        )
        return vmm_hdl, peer_u8_list[rank]


_T = TypeVar("_T")

SYMM_NUM_SLOTS: int = 3  # 0, 1: ping-pong slots; 2: legacy CUDA Graph slot
SYMM_GRAPH_SLOT: int = 2
SYMM_SLOT_ALIGN_BYTES: int = 256  # 256-byte alignment for SM100 TMA / UMMA outputs
SYMM_SLOT_ALIGN_ELEMS: int = 128  # 128 BF16 elements = 256 bytes
SYMM_SIG_BYTES: int = 4096  # [0:2048) legacy 1-shot; [2048:4096) SM100 monotonic-epoch (64 CTAs * 8 ranks)
SYMM_MONO_SIG_OFFSET_BYTES: int = 2048
SYMM_SM100_AR_CTAS: int = 64
SYMM_SM100_AR_THREADS: int = 512
SYMM_SM100_AR_P3_THREADS: int = 1024
SYMM_SIG_BF16_ELEMS: int = SYMM_SIG_BYTES // 2
SYMM_SIG_INT32_WORDS: int = SYMM_SIG_BYTES // 4
SYMM_MAX_1SHOT_CTAS: int = 64
SYMM_1SHOT_MAX_ELEMS: int = 81920
SYMM_BARRIER_CHANNELS: int = 8  # Eager rotating channels [0..7]; CUDA Graph channels [8..15] (< 32 max)

SMALL_M_THRESHOLD: int = 256
DEFAULT_MAX_COMM_BYTES: int = 20 * 1024 * 1024  # 20 MiB cap for chunked all_gather fallback
DEFAULT_SYMM_MAX_BYTES: int = 40 * 1024 * 1024  # 40 MiB cap for TP SymmetricMemory staging
DEFAULT_MAX_CHUNK_ROWS: int = 1024

_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)


def align_up(value: int, align: int = SYMM_SLOT_ALIGN_BYTES) -> int:
    """Round ``value`` up to the nearest multiple of ``align``."""
    if align <= 1:
        return int(value)
    return ((int(value) + align - 1) // align) * align


def pad8(items: Sequence[_T]) -> tuple[_T, ...]:
    """Pad a sequence of 1..8 peer items to length 8 for DCE'd Triton arguments."""
    if not items:
        raise ValueError("pad8 requires at least one item")
    pad = items[0]
    out = list(items)
    while len(out) < 8:
        out.append(pad)
    return tuple(out)


def _resolve_dev_idx(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


class SymmP2PPool:
    """Per-``(group_name, dev_idx, tag)`` bounded PyTorch SymmetricMemory NVLink P2P pool."""

    _LOCK = threading.Lock()
    _REGISTRY: dict[tuple[str, int, str], "SymmP2PPool"] = {}
    _FAST_CACHE: dict[tuple[int, int, str], "SymmP2PPool"] = {}

    def __init__(
        self,
        pg: Any,
        group_key: str,
        device: torch.device,
        world_size: int,
        *,
        tag: str = "default",
    ) -> None:
        self._pg_ref = weakref.ref(pg)
        self.group_key = group_key
        self.device = device
        self.dev_idx = _resolve_dev_idx(device)
        self.world_size = int(world_size)
        self.tag = tag
        self.unsupported = False
        self.rank: int = 0
        self.capacity_bytes: int = 0
        self.generation: int = 0
        self._barrier_seq: int = 0

        self._buf: torch.Tensor | None = None
        self._hdl: Any = None
        self._ptrs_dev: torch.Tensor | None = None
        self._peer_u8: tuple[torch.Tensor, ...] = ()
        self._peer_ptrs_8: tuple[torch.Tensor, ...] = ()

    @property
    def buf(self) -> torch.Tensor | None:
        return self._buf

    @property
    def hdl(self) -> Any:
        return self._hdl

    @property
    def ptrs_dev(self) -> torch.Tensor:
        if self._ptrs_dev is None:
            raise RuntimeError("SymmP2PPool has no active symmetric allocation")
        return self._ptrs_dev

    @property
    def peer_u8(self) -> tuple[torch.Tensor, ...]:
        return self._peer_u8

    @property
    def peer_ptrs_8(self) -> tuple[torch.Tensor, ...]:
        return self._peer_ptrs_8

    @classmethod
    def get_or_create(
        cls,
        group: Any,
        device: torch.device,
        needed_bytes: int,
        *,
        expected_world_size: int | None = None,
        tag: str = "default",
        max_bytes: int | None = None,
    ) -> "SymmP2PPool | None":
        """Look up or initialize a symmetric P2P pool for ``(group, device, tag)``."""
        if (
            not _HAS_SYMM_MEM
            or _symm_mem is None
            or not dist.is_available()
            or not dist.is_initialized()
        ):
            return None
        if device.type != "cuda":
            return None
        pg = dist.group.WORLD if group is None else group
        if pg is None:
            return None

        dev_idx = _resolve_dev_idx(device)
        fast_key = (id(pg), dev_idx, tag)
        pool = cls._FAST_CACHE.get(fast_key)
        if (
            pool is not None
            and pool._pg_ref() is pg
            and (expected_world_size is None or pool.world_size == expected_world_size)
        ):
            if pool.unsupported:
                return None
            if pool.capacity_bytes >= needed_bytes and pool._buf is not None:
                return pool
            with cls._LOCK:
                if pool.unsupported:
                    return None
                if pool.capacity_bytes >= needed_bytes and pool._buf is not None:
                    return pool
                if not pool.ensure_capacity(needed_bytes, max_bytes=max_bytes):
                    return None
                return pool

        with cls._LOCK:
            pool = cls._FAST_CACHE.get(fast_key)
            if (
                pool is not None
                and pool._pg_ref() is pg
                and (expected_world_size is None or pool.world_size == expected_world_size)
            ):
                if pool.unsupported:
                    return None
                if pool.capacity_bytes >= needed_bytes and pool._buf is not None:
                    return pool
                if not pool.ensure_capacity(needed_bytes, max_bytes=max_bytes):
                    return None
                return pool

            try:
                backend = dist.get_backend(pg)
            except Exception:
                return None
            if not _is_cuda_nccl_backend(backend):
                return None
            group_name = getattr(pg, "group_name", None)
            if not isinstance(group_name, str) or not group_name:
                return None
            try:
                world_size = int(dist.get_world_size(pg))
            except Exception:
                return None
            if world_size <= 1 or (
                expected_world_size is not None and world_size != expected_world_size
            ):
                return None
            if not _is_intra_node_process_group(pg, torch.device("cuda", int(dev_idx)), world_size):
                return None

            reg_key = (group_name, dev_idx, tag)
            pool = cls._REGISTRY.get(reg_key)
            if pool is None or pool._pg_ref() is not pg or pool.world_size != world_size:
                pool = cls(pg, group_name, device, world_size, tag=tag)
                cls._REGISTRY[reg_key] = pool
            cls._FAST_CACHE[fast_key] = pool

            if pool.unsupported:
                return None
            if pool.capacity_bytes < needed_bytes or pool._buf is None:
                if not pool.ensure_capacity(needed_bytes, max_bytes=max_bytes):
                    return None
            return pool

    def ensure_capacity(
        self,
        needed_bytes: int,
        *,
        max_bytes: int | None = None,
    ) -> bool:
        """Ensure symmetric buffer capacity >= ``needed_bytes``, quiescing before reallocation."""
        if self.unsupported:
            return False
        alloc_bytes = align_up(max(int(needed_bytes), SYMM_SIG_BYTES), 4096)
        if self._buf is not None and self.capacity_bytes >= alloc_bytes:
            return True
        if max_bytes is not None and alloc_bytes > max_bytes:
            return False
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SymmetricMemory P2P pool cannot grow during CUDA Graph capture; "
                "run warmup for the target shape before capture"
            )

        pg = self._pg_ref()
        if pg is None:
            self.unsupported = True
            return False

        if self._hdl is not None:
            # Quiesce all ranks before releasing old symmetric buffers.
            ch = self._barrier_seq & (SYMM_BARRIER_CHANNELS - 1)
            self._barrier_seq += 1
            self._hdl.barrier(channel=ch)
            torch.cuda.current_stream(self.device).synchronize()
            old_hdl = self._hdl
            self._peer_ptrs_8 = ()
            self._peer_u8 = ()
            self._ptrs_dev = None
            self._hdl = None
            self._buf = None
            self.capacity_bytes = 0
            if isinstance(old_hdl, _PosixVmmSymmHandle):
                old_hdl.close()

        # Under Ray single-GPU `CUDA_VISIBLE_DEVICES=<1 GPU>` (`dev_cnt < world_size`),
        # PyTorch's default `CUDASymmetricMemoryAllocator::rendezvous` rejects all ranks
        # with "detected allocations from overlapping devices" because every rank reports
        # logical `device_idx == 0`. Use CUDA Driver VMM `POSIX_FILE_DESCRIPTOR` mapping
        # directly when backend is not NVSHMEM and `0 < dev_cnt < world_size`.
        dev_cnt = int(torch.cuda.device_count())
        use_vmm_posix = False
        if dev_cnt > 0 and self.world_size > dev_cnt:
            get_backend = getattr(_symm_mem, "get_backend", None)
            symm_backend = ""
            if callable(get_backend):
                try:
                    symm_backend = str(get_backend(self.device))
                except Exception:
                    symm_backend = ""
            if symm_backend != "NVSHMEM":
                use_vmm_posix = True

        buf: torch.Tensor | None = None
        hdl: Any = None
        rank = 0
        ptrs_dev: torch.Tensor | None = None
        peer_u8: tuple[torch.Tensor, ...] = ()

        if use_vmm_posix:
            vmm_hdl, vmm_buf = _PosixVmmSymmHandle.create(
                pg,
                self.device,
                alloc_bytes,
                self.world_size,
                group_key=self.group_key,
                tag=self.tag,
                generation=self.generation + 1,
            )
            if vmm_hdl is None or vmm_buf is None:
                self.unsupported = True
                return False
            buf = vmm_buf
            hdl = vmm_hdl
            rank = vmm_hdl.rank
            ptrs_dev = torch.tensor(vmm_hdl.buffer_ptrs, dtype=torch.int64, device=self.device)
            peer_u8 = vmm_hdl._peer_u8
        else:
            alloc_ok = False
            try:
                with torch.cuda.device(self.device):
                    buf = _symm_mem.empty((alloc_bytes,), dtype=torch.uint8, device=self.device)
                    buf.zero_()
                    # PyTorch CUDASymmetricMemoryAllocator::alloc() zeroes the internal signal_pad via
                    # host-asynchronous cudaMemset() on the default stream, and buf.zero_() runs on
                    # current_stream. Quiesce both streams (never device-wide synchronize, which would
                    # stall FSDP2's forward-prefetch stream) BEFORE rendezvous() exposes signal_pad / buf
                    # pointers to peers so a slower rank's queued cudaMemset cannot wipe a peer's barrier signal.
                    default_stream = torch.cuda.default_stream(self.device)
                    default_stream.synchronize()
                    cur_stream = torch.cuda.current_stream(self.device)
                    if cur_stream != default_stream:
                        cur_stream.synchronize()
                    alloc_ok = True
            except (RuntimeError, OSError, NotImplementedError, TypeError, ValueError):
                buf = None
                alloc_ok = False

            if not _collective_all_ok(pg, self.device, alloc_ok):
                buf = None
                self.unsupported = True
                return False

            rdv_ok = False
            try:
                with torch.cuda.device(self.device):
                    hdl = _symm_mem.rendezvous(buf, pg)
                    if hdl is not None and int(hdl.world_size) == self.world_size:
                        ptrs = list(hdl.buffer_ptrs)
                        if len(ptrs) == self.world_size and all(int(p) != 0 for p in ptrs):
                            rank = int(hdl.rank)
                            ptrs_dev = torch.tensor(ptrs, dtype=torch.int64, device=self.device)
                            peer_u8 = tuple(
                                hdl.get_buffer(r, (alloc_bytes,), torch.uint8, storage_offset=0)
                                for r in range(self.world_size)
                            )
                            rdv_ok = True
            except (RuntimeError, OSError, NotImplementedError, TypeError, ValueError):
                rdv_ok = False

            if not _collective_all_ok(pg, self.device, rdv_ok):
                peer_u8 = ()
                ptrs_dev = None
                hdl = None
                buf = None
                self.unsupported = True
                return False

        barrier_ok = False
        try:
            with torch.cuda.device(self.device):
                # Initial barrier ensures every rank's zeroed buffer & signal pad are visible.
                assert hdl is not None
                hdl.barrier(channel=0)
                barrier_ok = True
        except (RuntimeError, OSError, NotImplementedError, TypeError, ValueError):
            barrier_ok = False

        if not _collective_all_ok(pg, self.device, barrier_ok):
            if isinstance(hdl, _PosixVmmSymmHandle):
                hdl.close()
            peer_u8 = ()
            ptrs_dev = None
            hdl = None
            buf = None
            self.unsupported = True
            return False

        self._buf = buf
        self._hdl = hdl
        self.rank = rank
        self._ptrs_dev = ptrs_dev
        self._peer_u8 = peer_u8
        self._peer_ptrs_8 = pad8(peer_u8)
        self.capacity_bytes = alloc_bytes
        self.generation += 1
        self._barrier_seq = 1
        return True

    def barrier(self, channel: int = 0) -> None:
        """Execute an on-device SymmetricMemory barrier on ``channel``."""
        if self._hdl is None:
            raise RuntimeError("SymmP2PPool barrier called without active allocation")
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # Disjoint channels [8..15] for CUDA Graph replay; caller encodes distinct phase channels.
            self._hdl.barrier(
                channel=SYMM_BARRIER_CHANNELS + (int(channel) & (SYMM_BARRIER_CHANNELS - 1))
            )
            return
        # Rotate across 8 eager channels [0..7] so two consecutive 1-phase SymmetricMemory barriers
        # never collide on the same signal-pad channel (eliminates ABA lost-signal overwrite deadlock).
        ch = self._barrier_seq & (SYMM_BARRIER_CHANNELS - 1)
        self._barrier_seq += 1
        self._hdl.barrier(channel=ch)


class SymmSlotRing:
    """Reusable 3-slot symmetric staging layout over a :class:`SymmP2PPool`.

    Slots ``0`` and ``1`` ping-pong across eager invocations (1 barrier per op),
    while slot ``2`` is reserved for CUDA Graph capture/replay (with a trailing
    quiesce barrier).
    """

    def __init__(
        self,
        pool: SymmP2PPool,
        *,
        slot_bytes: int,
        sig_bytes: int = 0,
        num_slots: int = SYMM_NUM_SLOTS,
        max_bytes: int | None = None,
        max_view_cache: int = 256,
    ) -> None:
        if num_slots < 3:
            raise ValueError(f"SymmSlotRing requires at least 3 slots, got {num_slots}")
        self.pool = pool
        self.num_slots = int(num_slots)
        self.max_bytes = max_bytes
        self.max_view_cache = int(max_view_cache)

        self._eager_slot: int = 0
        self._slot_bytes: int = 0
        self._sig_bytes: int = 0
        self._generation: int = -1

        self._slot_local_u8: tuple[torch.Tensor, ...] = ()
        self._slot_peers_u8_8: tuple[tuple[torch.Tensor, ...], ...] = ()
        self._slot_ptrs_dev: tuple[torch.Tensor, ...] = ()
        self._sig_peers_8: tuple[torch.Tensor, ...] = ()
        self._meta_ptrs_dev: torch.Tensor | None = None
        self._epoch_dev: torch.Tensor | None = None
        self._typed_slot_peers_8: dict[tuple[int, torch.dtype], tuple[torch.Tensor, ...]] = {}
        self._view_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._compiled_cache: dict[tuple[Any, ...], Any] = {}

        if not self.ensure_layout(slot_bytes, sig_bytes=sig_bytes):
            raise RuntimeError(
                f"SymmSlotRing failed to allocate layout "
                f"(slot_bytes={slot_bytes}, sig_bytes={sig_bytes}, "
                f"num_slots={self.num_slots}, max_bytes={self.max_bytes})"
            )

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    @property
    def sig_bytes(self) -> int:
        return self._sig_bytes

    @property
    def sig_peers_8(self) -> tuple[torch.Tensor, ...]:
        return self._sig_peers_8

    @property
    def meta_ptrs_dev(self) -> torch.Tensor | None:
        return self._meta_ptrs_dev

    @property
    def epoch_dev(self) -> torch.Tensor | None:
        return self._epoch_dev

    @property
    def compiled_cache(self) -> dict[tuple[Any, ...], Any]:
        return self._compiled_cache

    def ensure_layout(self, slot_bytes: int, *, sig_bytes: int | None = None) -> bool:
        """Ensure underlying pool capacity and rebuild slot slices if reallocated."""
        aligned_slot = align_up(max(int(slot_bytes), SYMM_SLOT_ALIGN_BYTES), SYMM_SLOT_ALIGN_BYTES)
        target_sig = self._sig_bytes if sig_bytes is None else align_up(int(sig_bytes), SYMM_SLOT_ALIGN_BYTES)
        total_bytes = self.num_slots * aligned_slot + target_sig
        if not self.pool.ensure_capacity(total_bytes, max_bytes=self.max_bytes):
            return False

        if (
            self._generation == self.pool.generation
            and self._slot_bytes == aligned_slot
            and self._sig_bytes == target_sig
        ):
            return True

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SymmSlotRing layout cannot be rebuilt during CUDA Graph capture; "
                "warm up the ring layout before capture"
            )

        peer_u8 = self.pool.peer_u8
        rank = self.pool.rank
        ptrs_dev = self.pool.ptrs_dev

        slot_local: list[torch.Tensor] = []
        slot_peers: list[tuple[torch.Tensor, ...]] = []
        slot_ptrs: list[torch.Tensor] = []
        for s in range(self.num_slots):
            off = s * aligned_slot
            end = off + aligned_slot
            slot_local.append(peer_u8[rank][off:end])
            slot_peers.append(pad8([p[off:end] for p in peer_u8]))
            slot_ptrs.append(ptrs_dev + off)

        meta_ptrs_dev: torch.Tensor | None = None
        epoch_dev: torch.Tensor | None = None
        if target_sig > 0:
            sig_off = self.num_slots * aligned_slot
            sig_end = sig_off + target_sig
            sig_peers = pad8([p[sig_off:sig_end].view(torch.int32) for p in peer_u8])
            mono_needed = SYMM_MONO_SIG_OFFSET_BYTES + SYMM_SM100_AR_CTAS * self.pool.world_size * 4
            if target_sig >= mono_needed:
                s0_ptrs = [int(t.data_ptr()) for t in slot_peers[0]]
                s1_ptrs = [int(t.data_ptr()) for t in slot_peers[1]]
                sg_ptrs = [int(t.data_ptr()) + SYMM_MONO_SIG_OFFSET_BYTES for t in sig_peers]
                meta_ptrs_dev = torch.tensor(
                    s0_ptrs + s1_ptrs + sg_ptrs,
                    dtype=torch.int64,
                    device=self.pool.device,
                )
                epoch_dev = torch.zeros(
                    (SYMM_SM100_AR_CTAS,),
                    dtype=torch.int32,
                    device=self.pool.device,
                )
                # Quiesce all ranks, zero local signal pad, and synchronize across ranks
                # so reused pools always start monotonic epochs cleanly at 0.
                if self.pool.hdl is not None:
                    self.pool.barrier(channel=0)
                sig_peers[rank].zero_()
                if self.pool.hdl is not None:
                    self.pool.barrier(channel=1)
        else:
            sig_peers = ()

        self._slot_bytes = aligned_slot
        self._sig_bytes = target_sig
        self._generation = self.pool.generation
        self._slot_local_u8 = tuple(slot_local)
        self._slot_peers_u8_8 = tuple(slot_peers)
        self._slot_ptrs_dev = tuple(slot_ptrs)
        self._sig_peers_8 = sig_peers
        self._meta_ptrs_dev = meta_ptrs_dev
        self._epoch_dev = epoch_dev
        self._typed_slot_peers_8.clear()
        self._view_cache.clear()
        self._compiled_cache.clear()
        self._eager_slot = 0
        return True

    def next_slot(self, *, is_capturing: bool) -> int:
        """Select slot ``2`` under CUDA Graph capture or ping-pong slots ``0, 1`` in eager."""
        if is_capturing:
            return SYMM_GRAPH_SLOT
        slot = self._eager_slot
        self._eager_slot ^= 1
        return slot

    def slot_ptrs_dev(self, slot: int) -> torch.Tensor:
        """Return ``int64[world_size]`` device pointers shifted to ``slot``."""
        return self._slot_ptrs_dev[slot]

    def slot_peers_8(self, slot: int, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, ...]:
        """Return an 8-padded tuple of peer views for ``slot`` cast to ``dtype``."""
        key = (slot, dtype)
        cached = self._typed_slot_peers_8.get(key)
        if cached is not None:
            return cached
        typed = tuple(t.view(dtype) for t in self._slot_peers_u8_8[slot])
        self._typed_slot_peers_8[key] = typed
        return typed

    def local_view(
        self,
        slot: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        byte_offset: int = 0,
    ) -> torch.Tensor:
        """Return a cached typed view into the local rank's buffer for ``slot``."""
        key = (slot, shape, dtype, byte_offset)
        view = self._view_cache.get(key)
        if view is not None:
            return view
        if len(self._view_cache) >= self.max_view_cache:
            self._view_cache.clear()
        nbytes = math.prod(shape) * dtype.itemsize
        end = byte_offset + nbytes
        if end > self._slot_bytes:
            raise RuntimeError(
                f"SymmSlotRing view ({shape}, {dtype}, offset={byte_offset}) exceeds slot_bytes={self._slot_bytes}"
            )
        view = self._slot_local_u8[slot][byte_offset:end].view(dtype).view(*shape)
        self._view_cache[key] = view
        return view

    def quiesce_graph_slot(self, *, channel: int = 1) -> None:
        """Barrier to quiesce slot ``2`` before the next CUDA Graph replay overwrites it."""
        self.pool.barrier(channel=channel)


def compute_bounded_comm_chunk_rows(
    m: int,
    n: int,
    world_size: int,
    *,
    chunk_rows: int | None = None,
    max_comm_bytes: int = DEFAULT_MAX_COMM_BYTES,
    small_m_threshold: int = SMALL_M_THRESHOLD,
    max_chunk_rows: int = DEFAULT_MAX_CHUNK_ROWS,
) -> int:
    """Return bounded row chunk size for ``all_gather`` so comm buffer stays <= ``max_comm_bytes``."""
    if m <= small_m_threshold:
        return max(1, m)
    if chunk_rows is not None:
        if chunk_rows <= 0:
            raise ValueError(f"chunk_rows must be > 0, got {chunk_rows}")
        return min(m, int(chunk_rows))
    row_bytes = world_size * n * 2  # BF16 gathered buffer across world_size ranks
    auto_rows = max(1, max_comm_bytes // max(1, row_bytes))
    capped = min(max_chunk_rows, auto_rows)
    if capped >= 512:
        pow2 = 1 << (capped.bit_length() - 1)
        return min(m, pow2)
    return min(m, capped)


def compute_symm_chunk_rows(
    n: int,
    *,
    chunk_rows: int | None = None,
    max_symm_bytes: int = DEFAULT_SYMM_MAX_BYTES,
    sig_bytes: int = SYMM_SIG_BYTES,
    num_slots: int = SYMM_NUM_SLOTS,
    max_chunk_rows: int = DEFAULT_MAX_CHUNK_ROWS,
    elem_size: int = 2,
) -> int:
    """Return bounded row chunk size for 3-slot ``SymmetricMemory`` staging <= ``max_symm_bytes``."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    payload_budget = max(0, max_symm_bytes - sig_bytes)
    max_slot_bytes = (payload_budget // (num_slots * SYMM_SLOT_ALIGN_BYTES)) * SYMM_SLOT_ALIGN_BYTES
    max_rows_by_cap = max_slot_bytes // (n * elem_size)
    if max_rows_by_cap < 1:
        return 0
    if chunk_rows is not None:
        if chunk_rows <= 0:
            raise ValueError(f"chunk_rows must be > 0, got {chunk_rows}")
        return min(int(chunk_rows), max_rows_by_cap)
    return min(max_chunk_rows, max_rows_by_cap)


# ---------------------------------------------------------------------------
# Shared Triton P2P Signal-Pad Barrier & Canonical BF16 Tree Reduction
# ---------------------------------------------------------------------------


@triton.jit
def p2p_sys_barrier(
    sig0_ptr,
    sig1_ptr,
    sig2_ptr,
    sig3_ptr,
    sig4_ptr,
    sig5_ptr,
    sig6_ptr,
    sig7_ptr,
    cta_id,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
) -> None:
    """Per-CTA system-scope NVLink P2P release/acquire barrier over 8-padded signal pads."""
    pid64 = cta_id + tl.zeros((), dtype=tl.int64)
    sig_off = pid64 * WORLD_SIZE + RANK

    if RANK != 0:
        tl.atomic_add(sig0_ptr + sig_off, 1, sem="release", scope="sys")
    if RANK != 1:
        tl.atomic_add(sig1_ptr + sig_off, 1, sem="release", scope="sys")
    if WORLD_SIZE >= 4:
        if RANK != 2:
            tl.atomic_add(sig2_ptr + sig_off, 1, sem="release", scope="sys")
        if RANK != 3:
            tl.atomic_add(sig3_ptr + sig_off, 1, sem="release", scope="sys")
    if WORLD_SIZE == 8:
        if RANK != 4:
            tl.atomic_add(sig4_ptr + sig_off, 1, sem="release", scope="sys")
        if RANK != 5:
            tl.atomic_add(sig5_ptr + sig_off, 1, sem="release", scope="sys")
        if RANK != 6:
            tl.atomic_add(sig6_ptr + sig_off, 1, sem="release", scope="sys")
        if RANK != 7:
            tl.atomic_add(sig7_ptr + sig_off, 1, sem="release", scope="sys")

    my_sig = (
        sig0_ptr
        if RANK == 0
        else (
            sig1_ptr
            if RANK == 1
            else (
                sig2_ptr
                if RANK == 2
                else (
                    sig3_ptr
                    if RANK == 3
                    else (
                        sig4_ptr
                        if RANK == 4
                        else (sig5_ptr if RANK == 5 else (sig6_ptr if RANK == 6 else sig7_ptr))
                    )
                )
            )
        )
    )
    wait_base = pid64 * WORLD_SIZE
    # Phase 2: All warps wait until every peer has arrived before any signal is
    # decremented. Without a CTA barrier between the volatile spin loops and
    # Thread 0's acquire decrement, Warp 0 can reset my_sig back to 0 before
    # Warps 1..N observe it (deadlock).
    if RANK != 0:
        while tl.load(my_sig + wait_base + 0, volatile=True) == 0:
            pass
    if RANK != 1:
        while tl.load(my_sig + wait_base + 1, volatile=True) == 0:
            pass
    if WORLD_SIZE >= 4:
        if RANK != 2:
            while tl.load(my_sig + wait_base + 2, volatile=True) == 0:
                pass
        if RANK != 3:
            while tl.load(my_sig + wait_base + 3, volatile=True) == 0:
                pass
    if WORLD_SIZE == 8:
        if RANK != 4:
            while tl.load(my_sig + wait_base + 4, volatile=True) == 0:
                pass
        if RANK != 5:
            while tl.load(my_sig + wait_base + 5, volatile=True) == 0:
                pass
        if RANK != 6:
            while tl.load(my_sig + wait_base + 6, volatile=True) == 0:
                pass
        if RANK != 7:
            while tl.load(my_sig + wait_base + 7, volatile=True) == 0:
                pass

    tl.debug_barrier()

    # Phase 3: Thread 0 consumes peer signals with system-scope acquire
    # semantics, then a second CTA barrier publishes that acquire ordering to
    # every warp before peer payload loads execute.
    if RANK != 0:
        tl.atomic_add(my_sig + wait_base + 0, -1, sem="acquire", scope="sys")
    if RANK != 1:
        tl.atomic_add(my_sig + wait_base + 1, -1, sem="acquire", scope="sys")
    if WORLD_SIZE >= 4:
        if RANK != 2:
            tl.atomic_add(my_sig + wait_base + 2, -1, sem="acquire", scope="sys")
        if RANK != 3:
            tl.atomic_add(my_sig + wait_base + 3, -1, sem="acquire", scope="sys")
    if WORLD_SIZE == 8:
        if RANK != 4:
            tl.atomic_add(my_sig + wait_base + 4, -1, sem="acquire", scope="sys")
        if RANK != 5:
            tl.atomic_add(my_sig + wait_base + 5, -1, sem="acquire", scope="sys")
        if RANK != 6:
            tl.atomic_add(my_sig + wait_base + 6, -1, sem="acquire", scope="sys")
        if RANK != 7:
            tl.atomic_add(my_sig + wait_base + 7, -1, sem="acquire", scope="sys")

    tl.debug_barrier()


@triton.jit
def load_and_reduce_tree(
    p0_ptr,
    p1_ptr,
    p2_ptr,
    p3_ptr,
    p4_ptr,
    p5_ptr,
    p6_ptr,
    p7_ptr,
    offs,
    mask,
    NUM_LEAVES: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    """Load ``NUM_LEAVES`` planes and reduce in exact canonical binary-tree order.

    When ``ROUND_BF16=True``, each binary-tree internal node rounds to BF16
    (``(left.f32 + right.f32).bf16``). When ``ROUND_BF16=False``, all internal
    additions remain strictly in IEEE FP32 (``add.rn.f32``).
    """
    l0 = tl.load(p0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if NUM_LEAVES == 1:
        if ROUND_BF16:
            res = l0.to(tl.bfloat16)
        else:
            res = l0
    else:
        l1 = tl.load(p1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if ROUND_BF16:
            s01 = (l0 + l1).to(tl.bfloat16)
        else:
            s01 = l0 + l1
        if NUM_LEAVES == 2:
            res = s01
        else:
            l2 = tl.load(p2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            l3 = tl.load(p3_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if ROUND_BF16:
                p23 = (l2 + l3).to(tl.bfloat16)
                q03 = (s01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
            else:
                q03 = s01 + (l2 + l3)
            if NUM_LEAVES == 4:
                res = q03
            else:
                l4 = tl.load(p4_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                l5 = tl.load(p5_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                l6 = tl.load(p6_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                l7 = tl.load(p7_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if ROUND_BF16:
                    p45 = (l4 + l5).to(tl.bfloat16).to(tl.float32)
                    p67 = (l6 + l7).to(tl.bfloat16).to(tl.float32)
                    q47 = (p45 + p67).to(tl.bfloat16)
                    res = (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)
                else:
                    s45 = l4 + l5
                    s67 = l6 + l7
                    res = q03 + (s45 + s67)
    return res


@triton.jit
def load_and_reduce_bf16_tree(
    p0_ptr,
    p1_ptr,
    p2_ptr,
    p3_ptr,
    p4_ptr,
    p5_ptr,
    p6_ptr,
    p7_ptr,
    offs,
    mask,
    NUM_LEAVES: tl.constexpr,
):
    """Load ``NUM_LEAVES`` BF16 slices and reduce in exact canonical binary-tree order."""
    return load_and_reduce_tree(
        p0_ptr,
        p1_ptr,
        p2_ptr,
        p3_ptr,
        p4_ptr,
        p5_ptr,
        p6_ptr,
        p7_ptr,
        offs,
        mask,
        NUM_LEAVES=NUM_LEAVES,
        ROUND_BF16=True,
    )


@triton.jit(do_not_specialize=["elem_count"])
def canonical_tree_reduce_kernel(
    leaves_ptr,
    out_ptr,
    elem_count,
    stride_plane,
    NUM_LEAVES: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND_BF16: tl.constexpr,
) -> None:
    """Reduce ``[NUM_LEAVES, ...]`` leaves in exact canonical BF16 or FP32 binary-tree order."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = elem_count + tl.zeros((), dtype=tl.int64)
    ps64 = stride_plane + tl.zeros((), dtype=tl.int64)
    mask = offs < n64

    res = load_and_reduce_tree(
        leaves_ptr,
        leaves_ptr + ps64,
        leaves_ptr + 2 * ps64,
        leaves_ptr + 3 * ps64,
        leaves_ptr + 4 * ps64,
        leaves_ptr + 5 * ps64,
        leaves_ptr + 6 * ps64,
        leaves_ptr + 7 * ps64,
        offs,
        mask,
        NUM_LEAVES=NUM_LEAVES,
        ROUND_BF16=ROUND_BF16,
    )
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _canonical_bf16_tree_reduce_kernel(
    leaves_ptr,
    out_ptr,
    elem_count,
    stride_plane,
    NUM_LEAVES: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Reduce ``[NUM_LEAVES, M, N]`` BF16 leaves in exact canonical binary-tree order."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = elem_count + tl.zeros((), dtype=tl.int64)
    ps64 = stride_plane + tl.zeros((), dtype=tl.int64)
    mask = offs < n64

    res = load_and_reduce_tree(
        leaves_ptr,
        leaves_ptr + ps64,
        leaves_ptr + 2 * ps64,
        leaves_ptr + 3 * ps64,
        leaves_ptr + 4 * ps64,
        leaves_ptr + 5 * ps64,
        leaves_ptr + 6 * ps64,
        leaves_ptr + 7 * ps64,
        offs,
        mask,
        NUM_LEAVES=NUM_LEAVES,
        ROUND_BF16=True,
    )
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit(do_not_specialize=["elem_count"])
def p2p_tree_reduce_kernel(
    p0_ptr,
    p1_ptr,
    p2_ptr,
    p3_ptr,
    p4_ptr,
    p5_ptr,
    p6_ptr,
    p7_ptr,
    out_ptr,
    elem_count,
    TP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROUND_BF16: tl.constexpr,
) -> None:
    """Reduce ``TP_SIZE`` NVLink P2P peer BF16 or FP32 buffers in canonical binary-tree order."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = elem_count + tl.zeros((), dtype=tl.int64)
    mask = offs < n64

    res = load_and_reduce_tree(
        p0_ptr,
        p1_ptr,
        p2_ptr,
        p3_ptr,
        p4_ptr,
        p5_ptr,
        p6_ptr,
        p7_ptr,
        offs,
        mask,
        NUM_LEAVES=TP_SIZE,
        ROUND_BF16=ROUND_BF16,
    )
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _p2p_tree_reduce_kernel(
    p0_ptr,
    p1_ptr,
    p2_ptr,
    p3_ptr,
    p4_ptr,
    p5_ptr,
    p6_ptr,
    p7_ptr,
    out_ptr,
    elem_count,
    TP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Reduce ``TP_SIZE`` NVLink P2P peer BF16 buffers in canonical binary-tree order."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = elem_count + tl.zeros((), dtype=tl.int64)
    mask = offs < n64

    res = load_and_reduce_tree(
        p0_ptr,
        p1_ptr,
        p2_ptr,
        p3_ptr,
        p4_ptr,
        p5_ptr,
        p6_ptr,
        p7_ptr,
        offs,
        mask,
        NUM_LEAVES=TP_SIZE,
        ROUND_BF16=True,
    )
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _fused_p2p_barrier_reduce_kernel(
    p0_ptr,
    p1_ptr,
    p2_ptr,
    p3_ptr,
    p4_ptr,
    p5_ptr,
    p6_ptr,
    p7_ptr,
    sig0_ptr,
    sig1_ptr,
    sig2_ptr,
    sig3_ptr,
    sig4_ptr,
    sig5_ptr,
    sig6_ptr,
    sig7_ptr,
    out_ptr,
    elem_count,
    RANK: tl.constexpr,
    TP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """1-shot fused NVLink P2P per-CTA release/acquire barrier + canonical tree reduction."""
    pid = tl.program_id(0).to(tl.int64)
    p2p_sys_barrier(
        sig0_ptr,
        sig1_ptr,
        sig2_ptr,
        sig3_ptr,
        sig4_ptr,
        sig5_ptr,
        sig6_ptr,
        sig7_ptr,
        pid,
        RANK=RANK,
        WORLD_SIZE=TP_SIZE,
    )
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = elem_count + tl.zeros((), dtype=tl.int64)
    mask = offs < n64
    res = load_and_reduce_bf16_tree(
        p0_ptr,
        p1_ptr,
        p2_ptr,
        p3_ptr,
        p4_ptr,
        p5_ptr,
        p6_ptr,
        p7_ptr,
        offs,
        mask,
        NUM_LEAVES=TP_SIZE,
    )
    tl.store(out_ptr + offs, res, mask=mask)


def launch_tree_reduce(leaves: torch.Tensor, output: torch.Tensor) -> None:
    """Launch :func:`_canonical_bf16_tree_reduce_kernel` without redundant validation."""
    num_leaves, m, n = map(int, leaves.shape)
    if m == 0 or n == 0:
        return
    if num_leaves == 1:
        output.copy_(leaves[0])
        return
    elem_count = m * n
    stride_plane = int(leaves.stride(0))
    block = 256 if elem_count <= 32768 else 1024
    warps = 4 if block == 256 else 8
    _canonical_bf16_tree_reduce_kernel[(triton.cdiv(elem_count, block),)](
        leaves,
        output,
        elem_count,
        stride_plane,
        NUM_LEAVES=num_leaves,
        BLOCK=block,
        num_warps=warps,
        num_stages=1,
    )


def canonical_bf16_tree_reduce(
    leaves: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce ``[K_leaves, M, N]`` BF16 tensor in canonical binary-tree order.

    Supports ``K_leaves in {1, 2, 4, 8}``. When ``K_leaves == 1``, copies or
    returns ``leaves[0]``. Every internal node rounds in BF16:
    ``(left.float() + right.float()).bfloat16()``.
    """
    if leaves.ndim != 3:
        raise RuntimeError(
            f"canonical_bf16_tree_reduce requires 3D [L, M, N], got {tuple(leaves.shape)}"
        )
    num_leaves, m, n = map(int, leaves.shape)
    if num_leaves not in (1, 2, 4, 8):
        raise ValueError(
            f"canonical_bf16_tree_reduce requires L in {{1, 2, 4, 8}}, got {num_leaves}"
        )
    if leaves.dtype is not torch.bfloat16:
        raise RuntimeError(f"canonical_bf16_tree_reduce requires BF16, got {leaves.dtype}")
    if not leaves.is_cuda:
        raise RuntimeError("canonical_bf16_tree_reduce requires a CUDA tensor")
    if leaves.stride(2) != 1 or leaves.stride(1) != n:
        raise RuntimeError("canonical_bf16_tree_reduce requires row-contiguous [M, N] planes")

    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "canonical_bf16_tree_reduce output must be preallocated during graph capture"
            )
        output = torch.empty((m, n), dtype=torch.bfloat16, device=leaves.device)
    else:
        if (
            tuple(output.shape) != (m, n)
            or output.dtype is not torch.bfloat16
            or output.device != leaves.device
            or not output.is_contiguous()
        ):
            raise RuntimeError(
                f"canonical_bf16_tree_reduce output must be contiguous BF16 {(m, n)}"
            )

    launch_tree_reduce(leaves, output)
    return output


def p2p_reduce_slot_into(
    ring: SymmSlotRing,
    slot: int,
    output: torch.Tensor,
    m: int,
    n: int,
    *,
    is_capturing: bool,
) -> None:
    """Reduce ``ring`` ``slot`` across peers into ``output`` using 1-shot or 2-step P2P."""
    elem_count = m * n
    if elem_count == 0:
        return
    pool = ring.pool
    if pool.world_size not in (2, 4, 8):
        raise ValueError(
            f"p2p_reduce_slot_into requires world_size in (2, 4, 8), got {pool.world_size}"
        )
    peers = ring.slot_peers_8(slot, torch.bfloat16)
    elem_div16 = (elem_count & 15) == 0
    # Triton specializes integer scalar arg == 1 as constexpr (removing it from
    # the compiled ABI), so isolate elem_count == 1 in the compiled kernel cache.
    elem_eq1 = elem_count == 1
    out_div16 = (output.data_ptr() & 15) == 0
    compiled_cache = ring.compiled_cache

    one_shot_block = 4096 if elem_count <= 4096 else 2048
    one_shot_nctas = triton.cdiv(elem_count, one_shot_block)
    if (
        not is_capturing
        and elem_count <= SYMM_1SHOT_MAX_ELEMS
        and ring.sig_peers_8
        and ring.sig_bytes >= one_shot_nctas * pool.world_size * 4
    ):
        block = one_shot_block
        nctas = one_shot_nctas
        sigs = ring.sig_peers_8
        ck_key = ("1shot", block, elem_div16, elem_eq1, out_div16)
        ck = compiled_cache.get(ck_key)
        if ck is not None:
            ck[nctas, 1, 1](
                peers[0],
                peers[1],
                peers[2],
                peers[3],
                peers[4],
                peers[5],
                peers[6],
                peers[7],
                sigs[0],
                sigs[1],
                sigs[2],
                sigs[3],
                sigs[4],
                sigs[5],
                sigs[6],
                sigs[7],
                output,
                elem_count,
            )
            return
        ck = _fused_p2p_barrier_reduce_kernel[(nctas,)](
            peers[0],
            peers[1],
            peers[2],
            peers[3],
            peers[4],
            peers[5],
            peers[6],
            peers[7],
            sigs[0],
            sigs[1],
            sigs[2],
            sigs[3],
            sigs[4],
            sigs[5],
            sigs[6],
            sigs[7],
            output,
            elem_count,
            RANK=pool.rank,
            TP_SIZE=pool.world_size,
            BLOCK=block,
            num_warps=8,
            num_stages=1,
        )
        compiled_cache[ck_key] = ck
        return

    pool.barrier(channel=0)
    block = 512 if elem_count <= 32768 else 1024
    warps = 4 if block == 512 else 8
    nctas = triton.cdiv(elem_count, block)
    ck_key = ("p2p", block, elem_div16, elem_eq1, out_div16)
    ck = compiled_cache.get(ck_key)
    if ck is not None:
        ck[nctas, 1, 1](
            peers[0],
            peers[1],
            peers[2],
            peers[3],
            peers[4],
            peers[5],
            peers[6],
            peers[7],
            output,
            elem_count,
        )
    else:
        ck = _p2p_tree_reduce_kernel[(nctas,)](
            peers[0],
            peers[1],
            peers[2],
            peers[3],
            peers[4],
            peers[5],
            peers[6],
            peers[7],
            output,
            elem_count,
            TP_SIZE=pool.world_size,
            BLOCK=block,
            num_warps=warps,
            num_stages=1,
        )
        compiled_cache[ck_key] = ck
    if is_capturing:
        ring.quiesce_graph_slot(channel=1)


# ---------------------------------------------------------------------------
# SM100 CuTe 1-Launch Monotonic-Epoch Ping-Pong NVLink P2P AllReduce
# ---------------------------------------------------------------------------

_SM100_P2P_AR_LOCK = threading.Lock()


def _sm100_p2p_ar_cache() -> dict[tuple[int, int, int, int, int, bool, bool], Callable[..., None]]:
    cache = getattr(_sm100_p2p_ar_cache, "_cache", None)
    if cache is None:
        cache = {}
        setattr(_sm100_p2p_ar_cache, "_cache", cache)
    return cache


def _select_sm100_p2p_protocol(world_size: int, elem_count: int, slot_bytes: int) -> int:
    """Collective-invariant SM100 P2P protocol.

    - ``0``: 1-stage unicast P2P push + local L2 canonical tree reduce (small/medium).
    - ``1``: Single-tile 2-stage unicast RS+AG (``TP >= 4``, fits in 1 slot).
    - ``2``: 1-stage pull fallback when ``slot_bytes`` is tight (``< 2 MiB``) and fits 1 slot.
    - ``3``: Single-launch in-kernel double-buffered pipelined multi-tile AllReduce
      (``TP in {2, 4, 8}``, handles arbitrary prefill payloads inside the ``<= 40 MiB`` pool).
    """
    n_bytes = elem_count * 2
    subslot_bytes = ((slot_bytes // world_size) // SYMM_SLOT_ALIGN_BYTES) * SYMM_SLOT_ALIGN_BYTES
    two_stage_thresh = 1310720 if world_size == 4 else (458752 if world_size == 8 else 1 << 60)
    if n_bytes <= subslot_bytes and elem_count <= two_stage_thresh:
        return 0
    if world_size >= 4:
        n_vec = elem_count // 8
        slice_vecs = (n_vec + world_size - 1) // world_size
        slice_bytes = align_up(slice_vecs * 16, SYMM_SLOT_ALIGN_BYTES)
        gather_bytes = align_up(n_vec * 16, SYMM_SLOT_ALIGN_BYTES)
        if world_size * slice_bytes + gather_bytes + world_size * 16 <= slot_bytes:
            return 1
        if n_bytes > slot_bytes or slot_bytes >= 2 * 1024 * 1024:
            return 3
    elif n_bytes > slot_bytes or slot_bytes >= 2 * 1024 * 1024:
        return 3
    return 2


def _compile_sm100_p2p_allreduce_runner(
    world_size: int,
    rank: int,
    n_ctas: int = SYMM_SM100_AR_CTAS,
    num_threads: int = SYMM_SM100_AR_THREADS,
    *,
    protocol: int = 0,
    has_residual: bool = False,
    has_pre_addend: bool = False,
) -> Callable[..., None]:
    """Compile and AOT-cache a 1-launch SM100 CuTe monotonic-epoch P2P AllReduce kernel.

    Specializes ``protocol``, ``has_residual``, and ``has_pre_addend`` at compile time
    so each regime compiles with minimal register footprint while sharing the same
    monotonic-epoch ``sig1/sig2`` and 2-slot ping-pong metadata:
    - ``0``: 256-bit 1-stage unicast P2P push + local L2 canonical tree reduce
      (1x/2x reg-cached fast paths).
    - ``1``: Single-tile 2-stage unicast Reduce-Scatter + All-Gather (``TP >= 4``).
    - ``2``: 1-stage pull fallback when ``slot_bytes`` is too tight for subslotting/2-stage.
    - ``3``: In-kernel pipelined multi-tile AllReduce over the 2/3 ping-pong slots
      (2-stage RS+AG with fused Stage-3/Stage-1 overlap for ``TP >= 4``, 1-stage push
      pipelining for ``TP == 2``), keeping staging strictly within ``<= 40 MiB``.
    """
    if world_size not in (2, 4, 8):
        raise ValueError(f"SM100 P2P AllReduce requires world_size in (2, 4, 8), got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank={rank} out of range for world_size={world_size}")
    if protocol not in (0, 1, 2, 3):
        raise ValueError(f"protocol must be in (0, 1, 2, 3), got {protocol}")
    if protocol == 1 and world_size < 4:
        raise ValueError(f"2-stage RS+AG protocol requires world_size >= 4, got {world_size}")

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

        from .cute_ptx_math import (
            bf16x2_add_rn as _p2p_bf16x2_add_tree,
            bf16x4_add_rn_i64 as _p2p_bf16x4_add_tree_i64,
        )
        from .cute_ptx_mem import (
            ld_global_cg_u16 as _p2p_ld_cg_u16,
            ld_global_cg_u32 as _p2p_ld_cg_u32,
            ld_global_cg_v4_i32 as _p2p_ld_cg_v4_u32,
            ld_global_cg_v4_u64 as _p2p_ld_cg_v4_u64,
            ld_global_nc_u64 as _p2p_ld_u64,
            ld_global_u16 as _p2p_ld_u16,
            ld_global_v4_i32 as _p2p_ld_v4_u32,
            ld_global_v4_u64 as _p2p_ld_v4_u64,
            st_global_cg_u16 as _p2p_st_cg_u16,
            st_global_cg_u32 as _p2p_st_cg_u32,
            st_global_cg_v4_u32 as _p2p_st_cg_v4_u32,
            st_global_cg_v4_u64 as _p2p_st_cg_v4_u64,
            st_global_u16 as _p2p_st_u16,
            st_global_v4_u32 as _p2p_st_v4_u32,
            st_global_v4_u64 as _p2p_st_v4_u64,
            st_release_sys_global_u32 as _p2p_st_rel_sys_u32,
            wait_acquire_sys_global_u32 as _p2p_wait_acq_sys_u32,
        )

        def _load_inp_u16(inp_ptr, pre_ptr, tboff, has_pre_c):
            v = _p2p_ld_u16(inp_ptr + tboff)
            if cutlass.const_expr(has_pre_c):
                v = _p2p_bf16x2_add_tree(v, _p2p_ld_u16(pre_ptr + tboff))
            return v

        def _load_inp_v4(inp_ptr, pre_ptr, boff, has_pre_c):
            v0, v1, v2, v3 = _p2p_ld_v4_u32(inp_ptr + boff)
            if cutlass.const_expr(has_pre_c):
                a0, a1, a2, a3 = _p2p_ld_v4_u32(pre_ptr + boff)
                v0 = _p2p_bf16x2_add_tree(v0, a0)
                v1 = _p2p_bf16x2_add_tree(v1, a1)
                v2 = _p2p_bf16x2_add_tree(v2, a2)
                v3 = _p2p_bf16x2_add_tree(v3, a3)
            return v0, v1, v2, v3

        def _load_inp_v4_u64(inp_ptr, pre_ptr, boff, has_pre_c):
            v0, v1, v2, v3 = _p2p_ld_v4_u64(inp_ptr + boff)
            if cutlass.const_expr(has_pre_c):
                a0, a1, a2, a3 = _p2p_ld_v4_u64(pre_ptr + boff)
                v0 = _p2p_bf16x4_add_tree_i64(v0, a0)
                v1 = _p2p_bf16x4_add_tree_i64(v1, a1)
                v2 = _p2p_bf16x4_add_tree_i64(v2, a2)
                v3 = _p2p_bf16x4_add_tree_i64(v3, a3)
            return v0, v1, v2, v3

        def _push_peers_u16(ws_c, rk_c, off_expr, p0, p1, p2, p3, p4, p5, p6, p7, val):
            ptrs = (p0, p1, p2, p3, p4, p5, p6, p7)
            for step in range(1, ws_c):
                peer = (rk_c + step) % ws_c
                _p2p_st_cg_u16(ptrs[peer] + off_expr, val)

        def _push_peers_v4(ws_c, rk_c, off_expr, p0, p1, p2, p3, p4, p5, p6, p7, v0, v1, v2, v3):
            # Cyclic peer rotation (rank + 1, rank + 2, ...) eliminates N-to-1 NVLink ingress incast.
            ptrs = (p0, p1, p2, p3, p4, p5, p6, p7)
            for step in range(1, ws_c):
                peer = (rk_c + step) % ws_c
                _p2p_st_cg_v4_u32(ptrs[peer] + off_expr, v0, v1, v2, v3)

        def _push_peers_v4_u64(ws_c, rk_c, off_expr, p0, p1, p2, p3, p4, p5, p6, p7, v0, v1, v2, v3):
            ptrs = (p0, p1, p2, p3, p4, p5, p6, p7)
            for step in range(1, ws_c):
                peer = (rk_c + step) % ws_c
                _p2p_st_cg_v4_u64(ptrs[peer] + off_expr, v0, v1, v2, v3)

        def _add_v4_u64(a, b):
            return (
                _p2p_bf16x4_add_tree_i64(a[0], b[0]),
                _p2p_bf16x4_add_tree_i64(a[1], b[1]),
                _p2p_bf16x4_add_tree_i64(a[2], b[2]),
                _p2p_bf16x4_add_tree_i64(a[3], b[3]),
            )

        def _reduce_v4_u64_from_peers(ws_c, rk_c, own_v, my_p, subslot_bytes, boff):
            # Pairwise canonical binary-tree reduction keeps live registers bounded (<= 24 regs even at TP=8).
            a = own_v if cutlass.const_expr(rk_c == 0) else _p2p_ld_cg_v4_u64(my_p + boff)
            b = own_v if cutlass.const_expr(rk_c == 1) else _p2p_ld_cg_v4_u64(my_p + subslot_bytes + boff)
            p01 = _add_v4_u64(a, b)
            if cutlass.const_expr(ws_c == 2):
                return p01
            c = own_v if cutlass.const_expr(rk_c == 2) else _p2p_ld_cg_v4_u64(my_p + cutlass.Int64(2) * subslot_bytes + boff)
            d = own_v if cutlass.const_expr(rk_c == 3) else _p2p_ld_cg_v4_u64(my_p + cutlass.Int64(3) * subslot_bytes + boff)
            q03 = _add_v4_u64(p01, _add_v4_u64(c, d))
            if cutlass.const_expr(ws_c == 4):
                return q03
            e = own_v if cutlass.const_expr(rk_c == 4) else _p2p_ld_cg_v4_u64(my_p + cutlass.Int64(4) * subslot_bytes + boff)
            f = own_v if cutlass.const_expr(rk_c == 5) else _p2p_ld_cg_v4_u64(my_p + cutlass.Int64(5) * subslot_bytes + boff)
            p45 = _add_v4_u64(e, f)
            g = own_v if cutlass.const_expr(rk_c == 6) else _p2p_ld_cg_v4_u64(my_p + cutlass.Int64(6) * subslot_bytes + boff)
            h = own_v if cutlass.const_expr(rk_c == 7) else _p2p_ld_cg_v4_u64(my_p + cutlass.Int64(7) * subslot_bytes + boff)
            q47 = _add_v4_u64(p45, _add_v4_u64(g, h))
            return _add_v4_u64(q03, q47)

        def _store_v4_u64_with_opt_res(out_ptr, res_ptr, boff, q0, q1, q2, q3, has_res_c):
            if cutlass.const_expr(has_res_c):
                r0, r1, r2, r3 = _p2p_ld_v4_u64(res_ptr + boff)
                q0 = _p2p_bf16x4_add_tree_i64(q0, r0)
                q1 = _p2p_bf16x4_add_tree_i64(q1, r1)
                q2 = _p2p_bf16x4_add_tree_i64(q2, r2)
                q3 = _p2p_bf16x4_add_tree_i64(q3, r3)
            _p2p_st_v4_u64(out_ptr + boff, q0, q1, q2, q3)

        @cute.jit
        def _rs_push_tile_v4(
            ws_c: cutlass.Constexpr[int],
            rk_c: cutlass.Constexpr[int],
            compact_c: cutlass.Constexpr[bool],
            has_pre_c: cutlass.Constexpr[bool],
            inp_ptr,
            pre_ptr,
            t_byte_off,
            cur_n_vec,
            tile_slice_vecs,
            slice_bytes,
            idx0,
            stride_vec,
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
        ):
            # Stream one contiguous slice per rotated peer so every step is a 1-to-1 NVLink bijection.
            ptrs = (p0, p1, p2, p3, p4, p5, p6, p7)
            for step in cutlass.range_constexpr(1, ws_c):
                peer = (rk_c + step) % ws_c
                peer_p = ptrs[peer]
                src_slot = (rk_c if rk_c < peer else (rk_c - 1)) if compact_c else rk_c
                dst_base = cutlass.Int64(src_slot) * slice_bytes
                peer_g_base = cutlass.Int64(peer) * tile_slice_vecs
                idx = idx0
                while idx < tile_slice_vecs:
                    g = peer_g_base + idx
                    if g < cur_n_vec:
                        lo = idx * cutlass.Int64(16)
                        v0, v1, v2, v3 = _load_inp_v4(
                            inp_ptr,
                            pre_ptr,
                            t_byte_off + g * cutlass.Int64(16),
                            has_pre_c,
                        )
                        _p2p_st_cg_v4_u32(peer_p + dst_base + lo, v0, v1, v2, v3)
                    idx = idx + stride_vec

        @cute.jit
        def _rs_reduce_and_ag_push_tile_v4(
            ws_c: cutlass.Constexpr[int],
            rk_c: cutlass.Constexpr[int],
            compact_c: cutlass.Constexpr[bool],
            has_pre_c: cutlass.Constexpr[bool],
            inp_ptr,
            pre_ptr,
            out_ptr,
            res_ptr,
            my_rs_p,
            t_byte_off,
            cur_n_vec,
            tile_slice_vecs,
            slice_bytes,
            gather_off,
            idx0,
            stride_vec,
            has_res_c: cutlass.Constexpr[bool],
            ap0,
            ap1,
            ap2,
            ap3,
            ap4,
            ap5,
            ap6,
            ap7,
        ):
            aptrs = (ap0, ap1, ap2, ap3, ap4, ap5, ap6, ap7)
            my_g_start = cutlass.Int64(rk_c) * tile_slice_vecs
            idx = idx0
            while idx < tile_slice_vecs:
                gidx = my_g_start + idx
                if gidx < cur_n_vec:
                    lo = idx * cutlass.Int64(16)
                    gboff = gidx * cutlass.Int64(16)
                    out_boff = t_byte_off + gboff
                    s0 = cutlass.Int64((0 if 0 < rk_c else 0) if compact_c else 0)
                    s1 = cutlass.Int64((1 if 1 < rk_c else 0) if compact_c else 1)
                    s2 = cutlass.Int64((2 if 2 < rk_c else 1) if compact_c else 2)
                    s3 = cutlass.Int64((3 if 3 < rk_c else 2) if compact_c else 3)
                    a = (
                        _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                        if cutlass.const_expr(rk_c == 0)
                        else _p2p_ld_cg_v4_u32(my_rs_p + s0 * slice_bytes + lo)
                    )
                    b = (
                        _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                        if cutlass.const_expr(rk_c == 1)
                        else _p2p_ld_cg_v4_u32(my_rs_p + s1 * slice_bytes + lo)
                    )
                    c = (
                        _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                        if cutlass.const_expr(rk_c == 2)
                        else _p2p_ld_cg_v4_u32(my_rs_p + s2 * slice_bytes + lo)
                    )
                    d = (
                        _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                        if cutlass.const_expr(rk_c == 3)
                        else _p2p_ld_cg_v4_u32(my_rs_p + s3 * slice_bytes + lo)
                    )
                    e = a
                    f = a
                    g = a
                    h = a
                    if cutlass.const_expr(ws_c == 8):
                        s4 = cutlass.Int64((4 if 4 < rk_c else 3) if compact_c else 4)
                        s5 = cutlass.Int64((5 if 5 < rk_c else 4) if compact_c else 5)
                        s6 = cutlass.Int64((6 if 6 < rk_c else 5) if compact_c else 6)
                        s7 = cutlass.Int64((7 if 7 < rk_c else 6) if compact_c else 7)
                        e = (
                            _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                            if cutlass.const_expr(rk_c == 4)
                            else _p2p_ld_cg_v4_u32(my_rs_p + s4 * slice_bytes + lo)
                        )
                        f = (
                            _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                            if cutlass.const_expr(rk_c == 5)
                            else _p2p_ld_cg_v4_u32(my_rs_p + s5 * slice_bytes + lo)
                        )
                        g = (
                            _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                            if cutlass.const_expr(rk_c == 6)
                            else _p2p_ld_cg_v4_u32(my_rs_p + s6 * slice_bytes + lo)
                        )
                        h = (
                            _load_inp_v4(inp_ptr, pre_ptr, out_boff, has_pre_c)
                            if cutlass.const_expr(rk_c == 7)
                            else _p2p_ld_cg_v4_u32(my_rs_p + s7 * slice_bytes + lo)
                        )
                    q0, q1, q2, q3 = _reduce_v4_tree(ws_c, a, b, c, d, e, f, g, h)
                    if cutlass.const_expr(compact_c):
                        for step in cutlass.range_constexpr(1, ws_c):
                            peer = (rk_c + step) % ws_c
                            src_slot = rk_c if rk_c < peer else (rk_c - 1)
                            _p2p_st_cg_v4_u32(
                                aptrs[peer] + cutlass.Int64(src_slot) * slice_bytes + lo,
                                q0, q1, q2, q3,
                            )
                    else:
                        _push_peers_v4(
                            ws_c,
                            rk_c,
                            gather_off + gboff,
                            ap0, ap1, ap2, ap3, ap4, ap5, ap6, ap7,
                            q0, q1, q2, q3,
                        )
                    _store_v4_with_opt_res(out_ptr, res_ptr, out_boff, q0, q1, q2, q3, has_res_c)
                idx = idx + stride_vec

        @cute.jit
        def _ag_copy_tile_v4(
            ws_c: cutlass.Constexpr[int],
            rk_c: cutlass.Constexpr[int],
            compact_c: cutlass.Constexpr[bool],
            my_ag_p,
            out_ptr,
            res_ptr,
            t_byte_off,
            cur_n_vec,
            tile_slice_vecs,
            slice_bytes,
            gather_off,
            idx0,
            stride_vec,
            has_res_c: cutlass.Constexpr[bool],
        ):
            for step in cutlass.range_constexpr(1, ws_c):
                peer = (rk_c + step) % ws_c
                peer_g_base = cutlass.Int64(peer) * tile_slice_vecs
                src_slot = peer if peer < rk_c else (peer - 1)
                src_base = my_ag_p + cutlass.Int64(src_slot) * slice_bytes
                idx = idx0
                while idx < tile_slice_vecs:
                    g = peer_g_base + idx
                    if g < cur_n_vec:
                        bo = g * cutlass.Int64(16)
                        if cutlass.const_expr(compact_c):
                            q0, q1, q2, q3 = _p2p_ld_cg_v4_u32(src_base + idx * cutlass.Int64(16))
                        else:
                            q0, q1, q2, q3 = _p2p_ld_cg_v4_u32(my_ag_p + gather_off + bo)
                        _store_v4_with_opt_res(
                            out_ptr, res_ptr, t_byte_off + bo, q0, q1, q2, q3, has_res_c
                        )
                    idx = idx + stride_vec

        def _reduce_v4_tree(ws_c, a, b, c, d, e, f, g, h):
            p01_0 = _p2p_bf16x2_add_tree(a[0], b[0])
            p01_1 = _p2p_bf16x2_add_tree(a[1], b[1])
            p01_2 = _p2p_bf16x2_add_tree(a[2], b[2])
            p01_3 = _p2p_bf16x2_add_tree(a[3], b[3])
            if cutlass.const_expr(ws_c == 2):
                return p01_0, p01_1, p01_2, p01_3
            q03_0 = _p2p_bf16x2_add_tree(p01_0, _p2p_bf16x2_add_tree(c[0], d[0]))
            q03_1 = _p2p_bf16x2_add_tree(p01_1, _p2p_bf16x2_add_tree(c[1], d[1]))
            q03_2 = _p2p_bf16x2_add_tree(p01_2, _p2p_bf16x2_add_tree(c[2], d[2]))
            q03_3 = _p2p_bf16x2_add_tree(p01_3, _p2p_bf16x2_add_tree(c[3], d[3]))
            if cutlass.const_expr(ws_c == 4):
                return q03_0, q03_1, q03_2, q03_3
            q47_0 = _p2p_bf16x2_add_tree(
                _p2p_bf16x2_add_tree(e[0], f[0]), _p2p_bf16x2_add_tree(g[0], h[0])
            )
            q47_1 = _p2p_bf16x2_add_tree(
                _p2p_bf16x2_add_tree(e[1], f[1]), _p2p_bf16x2_add_tree(g[1], h[1])
            )
            q47_2 = _p2p_bf16x2_add_tree(
                _p2p_bf16x2_add_tree(e[2], f[2]), _p2p_bf16x2_add_tree(g[2], h[2])
            )
            q47_3 = _p2p_bf16x2_add_tree(
                _p2p_bf16x2_add_tree(e[3], f[3]), _p2p_bf16x2_add_tree(g[3], h[3])
            )
            return (
                _p2p_bf16x2_add_tree(q03_0, q47_0),
                _p2p_bf16x2_add_tree(q03_1, q47_1),
                _p2p_bf16x2_add_tree(q03_2, q47_2),
                _p2p_bf16x2_add_tree(q03_3, q47_3),
            )

        def _store_v4_with_opt_res(out_ptr, res_ptr, boff, q0, q1, q2, q3, has_res_c):
            if cutlass.const_expr(has_res_c):
                r0, r1, r2, r3 = _p2p_ld_v4_u32(res_ptr + boff)
                q0 = _p2p_bf16x2_add_tree(q0, r0)
                q1 = _p2p_bf16x2_add_tree(q1, r1)
                q2 = _p2p_bf16x2_add_tree(q2, r2)
                q3 = _p2p_bf16x2_add_tree(q3, r3)
            _p2p_st_v4_u32(out_ptr + boff, q0, q1, q2, q3)

        def _reduce_u16_with_opt_res(ws_c, out_ptr, res_ptr, tboff, t0, t1, t2, t3, t4, t5, t6, t7, has_res_c):
            tp01 = _p2p_bf16x2_add_tree(t0, t1)
            if cutlass.const_expr(ws_c == 2):
                acc = tp01
            else:
                tq03 = _p2p_bf16x2_add_tree(tp01, _p2p_bf16x2_add_tree(t2, t3))
                if cutlass.const_expr(ws_c == 4):
                    acc = tq03
                else:
                    tq47 = _p2p_bf16x2_add_tree(
                        _p2p_bf16x2_add_tree(t4, t5),
                        _p2p_bf16x2_add_tree(t6, t7),
                    )
                    acc = _p2p_bf16x2_add_tree(tq03, tq47)
            if cutlass.const_expr(has_res_c):
                acc = _p2p_bf16x2_add_tree(acc, _p2p_ld_u16(res_ptr + tboff))
            _p2p_st_u16(out_ptr + tboff, acc)

        class _Sm100P2pAllReduceKernel:
            def __init__(
                self,
                ws: int,
                r: int,
                ctas: int,
                threads: int,
                proto: int,
                with_res: bool,
                with_pre: bool = False,
            ):
                self.world_size = ws
                self.rank = r
                self.n_ctas = ctas
                self.num_threads = threads
                self.protocol = proto
                self.has_residual = with_res
                self.has_pre_addend = with_pre
                self.ws_shift = 1 if ws == 2 else (2 if ws == 4 else 3)

            @cute.jit
            def __call__(
                self,
                mInp,
                mOut,
                mRes,
                mPre,
                mMeta,
                mEpoch,
                slot_bytes,
                stream,
            ):
                self.kernel(mInp, mOut, mRes, mPre, mMeta, mEpoch, slot_bytes).launch(
                    grid=(self.n_ctas, 1, 1),
                    block=(self.num_threads, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(
                self,
                mInp,
                mOut,
                mRes,
                mPre,
                mMeta,
                mEpoch,
                slot_bytes,
            ):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                pid = cutlass.Int64(bidx)
                tid = cutlass.Int64(tidx)

                inp_ptr = mInp.iterator.toint()
                out_ptr = mOut.iterator.toint()
                res_ptr = mRes.iterator.toint()
                pre_ptr = mPre.iterator.toint()
                meta_ptr = mMeta.iterator.toint()
                epoch_ptr = mEpoch.iterator.toint()
                n_elems = cutlass.Int64(cute.size(mInp))
                n_vec = n_elems >> cutlass.Int64(3)
                tail_start = n_vec << cutlass.Int64(3)
                tail_count = n_elems - tail_start

                stride_vec = cutlass.Int64(self.n_ctas * self.num_threads)
                idx0 = pid * cutlass.Int64(self.num_threads) + tid
                ws64 = cutlass.Int64(self.world_size)
                rk64 = cutlass.Int64(self.rank)
                ep_addr = epoch_ptr + pid * cutlass.Int64(4)

                # Preload immutable slot-0 base pointers and signal addresses BEFORE
                # griddepcontrol_wait() so pointer fetches overlap with upstream PDL kernels.
                b0 = _p2p_ld_u64(meta_ptr + cutlass.Int64(0))
                b1 = _p2p_ld_u64(meta_ptr + cutlass.Int64(8))
                b2 = (
                    _p2p_ld_u64(meta_ptr + cutlass.Int64(16))
                    if cutlass.const_expr(self.world_size >= 4)
                    else b0
                )
                b3 = (
                    _p2p_ld_u64(meta_ptr + cutlass.Int64(24))
                    if cutlass.const_expr(self.world_size >= 4)
                    else b0
                )
                b4 = (
                    _p2p_ld_u64(meta_ptr + cutlass.Int64(32))
                    if cutlass.const_expr(self.world_size == 8)
                    else b0
                )
                b5 = (
                    _p2p_ld_u64(meta_ptr + cutlass.Int64(40))
                    if cutlass.const_expr(self.world_size == 8)
                    else b0
                )
                b6 = (
                    _p2p_ld_u64(meta_ptr + cutlass.Int64(48))
                    if cutlass.const_expr(self.world_size == 8)
                    else b0
                )
                b7 = (
                    _p2p_ld_u64(meta_ptr + cutlass.Int64(56))
                    if cutlass.const_expr(self.world_size == 8)
                    else b0
                )
                peer_sig_addr = cutlass.Int64(0)
                my_sig_addr = cutlass.Int64(0)
                if tidx < self.world_size and tidx != self.rank:
                    peer_sig = _p2p_ld_u64(
                        meta_ptr + cutlass.Int64(128) + tid * cutlass.Int64(8)
                    )
                    my_sig = _p2p_ld_u64(
                        meta_ptr + cutlass.Int64(128) + rk64 * cutlass.Int64(8)
                    )
                    peer_sig_addr = peer_sig + (pid * ws64 + rk64) * cutlass.Int64(4)
                    my_sig_addr = my_sig + (pid * ws64 + tid) * cutlass.Int64(4)

                # Wait for preceding PDL producer (e.g. GEMM or prior AllReduce) strictly
                # BEFORE reading epoch_dev, inp_ptr, pre_ptr, or res_ptr.
                cute.arch.griddepcontrol_wait()

                slot_ep = _p2p_ld_cg_u32(ep_addr) + cutlass.Int32(1)
                slot = slot_ep & cutlass.Int32(1)
                sig1 = slot_ep * cutlass.Int32(2) - cutlass.Int32(1)
                slot_off = cutlass.Int64(slot) * slot_bytes

                p0 = b0 + slot_off
                p1 = b1 + slot_off
                p2 = b2 + slot_off
                p3 = b3 + slot_off
                p4 = b4 + slot_off
                p5 = b5 + slot_off
                p6 = b6 + slot_off
                p7 = b7 + slot_off

                my_p = (
                    p0
                    if cutlass.const_expr(self.rank == 0)
                    else (
                        p1
                        if cutlass.const_expr(self.rank == 1)
                        else (
                            p2
                            if cutlass.const_expr(self.rank == 2)
                            else (
                                p3
                                if cutlass.const_expr(self.rank == 3)
                                else (
                                    p4
                                    if cutlass.const_expr(self.rank == 4)
                                    else (
                                        p5
                                        if cutlass.const_expr(self.rank == 5)
                                        else (p6 if cutlass.const_expr(self.rank == 6) else p7)
                                    )
                                )
                            )
                        )
                    )
                )

                idx = idx0

                if cutlass.const_expr(self.protocol == 0):
                    # --- Path 1: 256-bit 1-Stage Unicast P2P Push + Local L2 Canonical Tree Reduce ---
                    n_vec256 = n_elems >> cutlass.Int64(4)
                    tail_start256 = n_vec256 << cutlass.Int64(4)
                    tail_count256 = n_elems - tail_start256
                    subslot_bytes = (
                        slot_bytes >> cutlass.Int64(self.ws_shift + 8)
                    ) << cutlass.Int64(8)
                    my_sub_off = rk64 * subslot_bytes
                    t_local = cutlass.Int32(0)
                    if bidx == 0 and tid < tail_count256:
                        tboff = (tail_start256 + tid) * cutlass.Int64(2)
                        t_local = _load_inp_u16(inp_ptr, pre_ptr, tboff, self.has_pre_addend)
                        _push_peers_u16(
                            self.world_size,
                            self.rank,
                            my_sub_off + tboff,
                            p0, p1, p2, p3, p4, p5, p6, p7,
                            t_local,
                        )

                    if n_vec256 <= stride_vec:
                        v0 = cutlass.Int64(0)
                        v1 = cutlass.Int64(0)
                        v2 = cutlass.Int64(0)
                        v3 = cutlass.Int64(0)
                        if idx0 < n_vec256:
                            boff = idx0 * cutlass.Int64(32)
                            v0, v1, v2, v3 = _load_inp_v4_u64(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                            _push_peers_v4_u64(
                                self.world_size,
                                self.rank,
                                my_sub_off + boff,
                                p0, p1, p2, p3, p4, p5, p6, p7,
                                v0, v1, v2, v3,
                            )
                        cute.arch.barrier()
                        if tidx < self.world_size:
                            if tidx != self.rank:
                                _p2p_st_rel_sys_u32(peer_sig_addr, sig1)
                                _p2p_wait_acq_sys_u32(my_sig_addr, sig1)
                            else:
                                _p2p_st_cg_u32(ep_addr, slot_ep)
                        cute.arch.barrier()
                        cute.arch.griddepcontrol_launch_dependents()
                        if idx0 < n_vec256:
                            boff = idx0 * cutlass.Int64(32)
                            q0, q1, q2, q3 = _reduce_v4_u64_from_peers(
                                self.world_size, self.rank, (v0, v1, v2, v3), my_p, subslot_bytes, boff,
                            )
                            _store_v4_u64_with_opt_res(
                                out_ptr, res_ptr, boff, q0, q1, q2, q3, self.has_residual
                            )
                    elif n_vec256 <= stride_vec * cutlass.Int64(2):
                        idx1 = idx0 + stride_vec
                        boff0 = idx0 * cutlass.Int64(32)
                        v0, v1, v2, v3 = _load_inp_v4_u64(inp_ptr, pre_ptr, boff0, self.has_pre_addend)
                        w0 = cutlass.Int64(0)
                        w1 = cutlass.Int64(0)
                        w2 = cutlass.Int64(0)
                        w3 = cutlass.Int64(0)
                        if idx1 < n_vec256:
                            w0, w1, w2, w3 = _load_inp_v4_u64(
                                inp_ptr, pre_ptr, idx1 * cutlass.Int64(32), self.has_pre_addend
                            )
                        _push_peers_v4_u64(
                            self.world_size,
                            self.rank,
                            my_sub_off + boff0,
                            p0, p1, p2, p3, p4, p5, p6, p7,
                            v0, v1, v2, v3,
                        )
                        if idx1 < n_vec256:
                            _push_peers_v4_u64(
                                self.world_size,
                                self.rank,
                                my_sub_off + idx1 * cutlass.Int64(32),
                                p0, p1, p2, p3, p4, p5, p6, p7,
                                w0, w1, w2, w3,
                            )
                        cute.arch.barrier()
                        if tidx < self.world_size:
                            if tidx != self.rank:
                                _p2p_st_rel_sys_u32(peer_sig_addr, sig1)
                                _p2p_wait_acq_sys_u32(my_sig_addr, sig1)
                            else:
                                _p2p_st_cg_u32(ep_addr, slot_ep)
                        cute.arch.barrier()
                        cute.arch.griddepcontrol_launch_dependents()
                        q0, q1, q2, q3 = _reduce_v4_u64_from_peers(
                            self.world_size, self.rank, (v0, v1, v2, v3), my_p, subslot_bytes, boff0,
                        )
                        _store_v4_u64_with_opt_res(
                            out_ptr, res_ptr, boff0, q0, q1, q2, q3, self.has_residual
                        )
                        if idx1 < n_vec256:
                            boff1 = idx1 * cutlass.Int64(32)
                            q0, q1, q2, q3 = _reduce_v4_u64_from_peers(
                                self.world_size, self.rank, (w0, w1, w2, w3), my_p, subslot_bytes, boff1,
                            )
                            _store_v4_u64_with_opt_res(
                                out_ptr, res_ptr, boff1, q0, q1, q2, q3, self.has_residual
                            )
                    else:
                        idx = idx0
                        while idx < n_vec256:
                            boff = idx * cutlass.Int64(32)
                            v0, v1, v2, v3 = _load_inp_v4_u64(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                            _push_peers_v4_u64(
                                self.world_size,
                                self.rank,
                                my_sub_off + boff,
                                p0, p1, p2, p3, p4, p5, p6, p7,
                                v0, v1, v2, v3,
                            )
                            idx = idx + stride_vec
                        cute.arch.barrier()
                        if tidx < self.world_size:
                            if tidx != self.rank:
                                _p2p_st_rel_sys_u32(peer_sig_addr, sig1)
                                _p2p_wait_acq_sys_u32(my_sig_addr, sig1)
                            else:
                                _p2p_st_cg_u32(ep_addr, slot_ep)
                        cute.arch.barrier()
                        cute.arch.griddepcontrol_launch_dependents()
                        idx = idx0
                        while idx < n_vec256:
                            boff = idx * cutlass.Int64(32)
                            own_v = _load_inp_v4_u64(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                            q0, q1, q2, q3 = _reduce_v4_u64_from_peers(
                                self.world_size, self.rank, own_v, my_p, subslot_bytes, boff,
                            )
                            _store_v4_u64_with_opt_res(
                                out_ptr, res_ptr, boff, q0, q1, q2, q3, self.has_residual
                            )
                            idx = idx + stride_vec

                    if bidx == 0 and tid < tail_count256:
                        tboff = (tail_start256 + tid) * cutlass.Int64(2)
                        t0 = t_local if cutlass.const_expr(self.rank == 0) else _p2p_ld_cg_u16(my_p + tboff)
                        t1 = t_local if cutlass.const_expr(self.rank == 1) else _p2p_ld_cg_u16(my_p + subslot_bytes + tboff)
                        t2 = t0
                        t3 = t0
                        t4 = t0
                        t5 = t0
                        t6 = t0
                        t7 = t0
                        if cutlass.const_expr(self.world_size >= 4):
                            t2 = t_local if cutlass.const_expr(self.rank == 2) else _p2p_ld_cg_u16(my_p + cutlass.Int64(2) * subslot_bytes + tboff)
                            t3 = t_local if cutlass.const_expr(self.rank == 3) else _p2p_ld_cg_u16(my_p + cutlass.Int64(3) * subslot_bytes + tboff)
                        if cutlass.const_expr(self.world_size == 8):
                            t4 = t_local if cutlass.const_expr(self.rank == 4) else _p2p_ld_cg_u16(my_p + cutlass.Int64(4) * subslot_bytes + tboff)
                            t5 = t_local if cutlass.const_expr(self.rank == 5) else _p2p_ld_cg_u16(my_p + cutlass.Int64(5) * subslot_bytes + tboff)
                            t6 = t_local if cutlass.const_expr(self.rank == 6) else _p2p_ld_cg_u16(my_p + cutlass.Int64(6) * subslot_bytes + tboff)
                            t7 = t_local if cutlass.const_expr(self.rank == 7) else _p2p_ld_cg_u16(my_p + cutlass.Int64(7) * subslot_bytes + tboff)
                        _reduce_u16_with_opt_res(
                            self.world_size, out_ptr, res_ptr, tboff,
                            t0, t1, t2, t3, t4, t5, t6, t7, self.has_residual,
                        )

                elif cutlass.const_expr(self.protocol == 1):
                    # --- Path 2: Single-Tile 2-Stage Unicast Reduce-Scatter + All-Gather (TP >= 4) ---
                    sig2 = slot_ep * cutlass.Int32(2)
                    slice_vecs = (
                        n_vec + cutlass.Int64(self.world_size - 1)
                    ) >> cutlass.Int64(self.ws_shift)
                    slice_bytes = (
                        (slice_vecs + cutlass.Int64(15)) >> cutlass.Int64(4)
                    ) << cutlass.Int64(8)
                    gather_off = slice_bytes << cutlass.Int64(self.ws_shift)
                    gather_bytes = (
                        (n_vec + cutlass.Int64(15)) >> cutlass.Int64(4)
                    ) << cutlass.Int64(8)
                    tail_2s_off = gather_off + gather_bytes
                    t_local = cutlass.Int32(0)
                    if bidx == 0 and tid < tail_count:
                        tboff = (tail_start + tid) * cutlass.Int64(2)
                        t_local = _load_inp_u16(inp_ptr, pre_ptr, tboff, self.has_pre_addend)
                        t_slot_off = tail_2s_off + rk64 * cutlass.Int64(16) + tid * cutlass.Int64(2)
                        _push_peers_u16(
                            self.world_size, self.rank, t_slot_off,
                            p0, p1, p2, p3, p4, p5, p6, p7, t_local,
                        )

                    # Stage 1: rotated-peer RS push (1-to-1 bijection per step, zero incast).
                    _rs_push_tile_v4(
                        self.world_size,
                        self.rank,
                        False,
                        self.has_pre_addend,
                        inp_ptr,
                        pre_ptr,
                        cutlass.Int64(0),
                        n_vec,
                        slice_vecs,
                        slice_bytes,
                        idx0,
                        stride_vec,
                        p0, p1, p2, p3, p4, p5, p6, p7,
                    )

                    cute.arch.barrier()
                    if tidx < self.world_size and tidx != self.rank:
                        _p2p_st_rel_sys_u32(peer_sig_addr, sig1)
                        _p2p_wait_acq_sys_u32(my_sig_addr, sig1)
                    cute.arch.barrier()

                    # Stage 2: reduce own slice in canonical tree order, store to out_ptr
                    # (with optional residual) and push reduced slice to peers' gather region.
                    _rs_reduce_and_ag_push_tile_v4(
                        self.world_size,
                        self.rank,
                        False,
                        self.has_pre_addend,
                        inp_ptr,
                        pre_ptr,
                        out_ptr,
                        res_ptr,
                        my_p,
                        cutlass.Int64(0),
                        n_vec,
                        slice_vecs,
                        slice_bytes,
                        gather_off,
                        idx0,
                        stride_vec,
                        self.has_residual,
                        p0, p1, p2, p3, p4, p5, p6, p7,
                    )

                    cute.arch.barrier()
                    if tidx < self.world_size:
                        if tidx != self.rank:
                            _p2p_st_rel_sys_u32(peer_sig_addr, sig2)
                            _p2p_wait_acq_sys_u32(my_sig_addr, sig2)
                        else:
                            _p2p_st_cg_u32(ep_addr, slot_ep)
                    cute.arch.barrier()
                    cute.arch.griddepcontrol_launch_dependents()

                    # Stage 3: copy peers' reduced slices from local gather buffer to out_ptr.
                    _ag_copy_tile_v4(
                        self.world_size,
                        self.rank,
                        False,
                        my_p,
                        out_ptr,
                        res_ptr,
                        cutlass.Int64(0),
                        n_vec,
                        slice_vecs,
                        slice_bytes,
                        gather_off,
                        idx0,
                        stride_vec,
                        self.has_residual,
                    )

                    if bidx == 0 and tid < tail_count:
                        tboff = (tail_start + tid) * cutlass.Int64(2)
                        t_base = my_p + tail_2s_off + tid * cutlass.Int64(2)
                        t0 = t_local if cutlass.const_expr(self.rank == 0) else _p2p_ld_cg_u16(t_base)
                        t1 = t_local if cutlass.const_expr(self.rank == 1) else _p2p_ld_cg_u16(t_base + cutlass.Int64(16))
                        t2 = t_local if cutlass.const_expr(self.rank == 2) else _p2p_ld_cg_u16(t_base + cutlass.Int64(32))
                        t3 = t_local if cutlass.const_expr(self.rank == 3) else _p2p_ld_cg_u16(t_base + cutlass.Int64(48))
                        t4 = t0
                        t5 = t0
                        t6 = t0
                        t7 = t0
                        if cutlass.const_expr(self.world_size == 8):
                            t4 = t_local if cutlass.const_expr(self.rank == 4) else _p2p_ld_cg_u16(t_base + cutlass.Int64(64))
                            t5 = t_local if cutlass.const_expr(self.rank == 5) else _p2p_ld_cg_u16(t_base + cutlass.Int64(80))
                            t6 = t_local if cutlass.const_expr(self.rank == 6) else _p2p_ld_cg_u16(t_base + cutlass.Int64(96))
                            t7 = t_local if cutlass.const_expr(self.rank == 7) else _p2p_ld_cg_u16(t_base + cutlass.Int64(112))
                        _reduce_u16_with_opt_res(
                            self.world_size, out_ptr, res_ptr, tboff,
                            t0, t1, t2, t3, t4, t5, t6, t7, self.has_residual,
                        )

                elif cutlass.const_expr(self.protocol == 3):
                    # --- Path 3: Single-Launch In-Kernel Double-Buffered Pipelined AllReduce ---
                    my_b = (
                        b0
                        if cutlass.const_expr(self.rank == 0)
                        else (
                            b1
                            if cutlass.const_expr(self.rank == 1)
                            else (
                                b2
                                if cutlass.const_expr(self.rank == 2)
                                else (
                                    b3
                                    if cutlass.const_expr(self.rank == 3)
                                    else (
                                        b4
                                        if cutlass.const_expr(self.rank == 4)
                                        else (
                                            b5
                                            if cutlass.const_expr(self.rank == 5)
                                            else (b6 if cutlass.const_expr(self.rank == 6) else b7)
                                        )
                                    )
                                )
                            )
                        )
                    )
                    if cutlass.const_expr(self.world_size == 2):
                        # TP=2: full-slot ping-pong unicast push (peer writes offset 0 of other rank's slot).
                        peer_b = b1 if cutlass.const_expr(self.rank == 0) else b0
                        max_tile_bytes = ((slot_bytes - cutlass.Int64(256)) >> cutlass.Int64(8)) << cutlass.Int64(8)
                        max_tile_vecs = max_tile_bytes >> cutlass.Int64(4)
                        num_tiles = (n_vec + max_tile_vecs - cutlass.Int64(1)) // max_tile_vecs
                        if num_tiles < cutlass.Int64(1):
                            num_tiles = cutlass.Int64(1)
                        tile_vecs = (n_vec + num_tiles - cutlass.Int64(1)) // num_tiles
                        tail_off_2 = ((tile_vecs + cutlass.Int64(15)) >> cutlass.Int64(4)) << cutlass.Int64(8)

                        t_local = cutlass.Int32(0)
                        if bidx == 0 and tid < tail_count:
                            tboff = (tail_start + tid) * cutlass.Int64(2)
                            t_local = _load_inp_u16(inp_ptr, pre_ptr, tboff, self.has_pre_addend)
                            _p2p_st_cg_u16(peer_b + slot_off + tail_off_2 + tid * cutlass.Int64(2), t_local)

                        tile_idx = cutlass.Int64(0)
                        cur_ep = slot_ep
                        while tile_idx < num_tiles:
                            cur_slot_off = cutlass.Int64(cur_ep & cutlass.Int32(1)) * slot_bytes
                            cur_my_p = my_b + cur_slot_off
                            cur_peer_p = peer_b + cur_slot_off
                            cur_sig1 = cur_ep * cutlass.Int32(2) - cutlass.Int32(1)
                            t_start = tile_idx * tile_vecs
                            cur_n_vec = n_vec - t_start
                            if cur_n_vec > tile_vecs:
                                cur_n_vec = tile_vecs
                            if cur_n_vec < cutlass.Int64(0):
                                cur_n_vec = cutlass.Int64(0)
                            t_byte_off = t_start * cutlass.Int64(16)

                            idx = idx0
                            while idx < cur_n_vec:
                                bo = idx * cutlass.Int64(16)
                                v0, v1, v2, v3 = _load_inp_v4(
                                    inp_ptr, pre_ptr, t_byte_off + bo, self.has_pre_addend
                                )
                                _p2p_st_cg_v4_u32(cur_peer_p + bo, v0, v1, v2, v3)
                                idx = idx + stride_vec

                            cute.arch.barrier()
                            if tidx < self.world_size:
                                if tidx != self.rank:
                                    _p2p_st_rel_sys_u32(peer_sig_addr, cur_sig1)
                                    _p2p_wait_acq_sys_u32(my_sig_addr, cur_sig1)
                                elif tile_idx + cutlass.Int64(1) == num_tiles:
                                    _p2p_st_cg_u32(ep_addr, cur_ep)
                            cute.arch.barrier()
                            if tile_idx + cutlass.Int64(1) == num_tiles:
                                cute.arch.griddepcontrol_launch_dependents()

                            if tile_idx == cutlass.Int64(0) and bidx == 0 and tid < tail_count:
                                tboff = (tail_start + tid) * cutlass.Int64(2)
                                t_peer = _p2p_ld_cg_u16(cur_my_p + tail_off_2 + tid * cutlass.Int64(2))
                                t0 = t_local if cutlass.const_expr(self.rank == 0) else t_peer
                                t1 = t_local if cutlass.const_expr(self.rank == 1) else t_peer
                                _reduce_u16_with_opt_res(
                                    self.world_size, out_ptr, res_ptr, tboff,
                                    t0, t1, t0, t0, t0, t0, t0, t0, self.has_residual,
                                )

                            idx = idx0
                            while idx < cur_n_vec:
                                bo = idx * cutlass.Int64(16)
                                out_boff = t_byte_off + bo
                                a = (
                                    _load_inp_v4(inp_ptr, pre_ptr, out_boff, self.has_pre_addend)
                                    if cutlass.const_expr(self.rank == 0)
                                    else _p2p_ld_cg_v4_u32(cur_my_p + bo)
                                )
                                b = (
                                    _load_inp_v4(inp_ptr, pre_ptr, out_boff, self.has_pre_addend)
                                    if cutlass.const_expr(self.rank == 1)
                                    else _p2p_ld_cg_v4_u32(cur_my_p + bo)
                                )
                                q0, q1, q2, q3 = _reduce_v4_tree(self.world_size, a, b, a, a, a, a, a, a)
                                _store_v4_with_opt_res(out_ptr, res_ptr, out_boff, q0, q1, q2, q3, self.has_residual)
                                idx = idx + stride_vec

                            tile_idx = tile_idx + cutlass.Int64(1)
                            cur_ep = cur_ep + cutlass.Int32(1)
                    else:
                        # TP in {4, 8}: 3-slot compact (ws-1)-slice pipelined RS+AG over
                        # slots {0, 1, 2} (zero extra HBM inside <= 40 MiB pool).
                        # Each slot stores (ws - 1) peer slices (+ 256B tail headroom), giving
                        # 17.77 MiB/tile at TP=4 (5 tiles for 16K prefill vs 13 host chunks).
                        peers_m1 = cutlass.Int64(self.world_size - 1)
                        max_slice_bytes = (
                            ((slot_bytes - cutlass.Int64(256)) // peers_m1) >> cutlass.Int64(8)
                        ) << cutlass.Int64(8)
                        max_slice_vecs = max_slice_bytes >> cutlass.Int64(4)
                        max_tile_vecs = max_slice_vecs << cutlass.Int64(self.ws_shift)
                        num_tiles = (n_vec + max_tile_vecs - cutlass.Int64(1)) // max_tile_vecs
                        if num_tiles < cutlass.Int64(1):
                            num_tiles = cutlass.Int64(1)
                        denom_ws = num_tiles << cutlass.Int64(self.ws_shift)
                        tile_slice_vecs = (n_vec + denom_ws - cutlass.Int64(1)) // denom_ws
                        tile_vecs = tile_slice_vecs << cutlass.Int64(self.ws_shift)
                        slice_bytes = (
                            (tile_slice_vecs + cutlass.Int64(15)) >> cutlass.Int64(4)
                        ) << cutlass.Int64(8)
                        tail_2s_off = peers_m1 * slice_bytes

                        # Start 3-slot permutation: s0 = slot_ep & 1 (guaranteed free from prior call),
                        # s1 = slot 2 (never written by protocols 0/1/2), s2 = 1 - (slot_ep & 1).
                        s0_off = slot_off
                        s1_off = cutlass.Int64(2) * slot_bytes
                        s2_off = cutlass.Int64((slot_ep + cutlass.Int32(1)) & cutlass.Int32(1)) * slot_bytes

                        # Prologue (tile 0): push scalar tail + RS(0) into s0_off.
                        t_local = cutlass.Int32(0)
                        if bidx == 0 and tid < tail_count:
                            tboff = (tail_start + tid) * cutlass.Int64(2)
                            t_local = _load_inp_u16(inp_ptr, pre_ptr, tboff, self.has_pre_addend)
                            t_slot_off = tail_2s_off + rk64 * cutlass.Int64(16) + tid * cutlass.Int64(2)
                            _push_peers_u16(
                                self.world_size, self.rank, t_slot_off,
                                p0, p1, p2, p3, p4, p5, p6, p7, t_local,
                            )

                        n_vec_0 = n_vec
                        if n_vec_0 > tile_vecs:
                            n_vec_0 = tile_vecs
                        _rs_push_tile_v4(
                            self.world_size,
                            self.rank,
                            True,
                            self.has_pre_addend,
                            inp_ptr,
                            pre_ptr,
                            cutlass.Int64(0),
                            n_vec_0,
                            tile_slice_vecs,
                            slice_bytes,
                            idx0,
                            stride_vec,
                            p0, p1, p2, p3, p4, p5, p6, p7,
                        )

                        cute.arch.barrier()
                        if tidx < self.world_size and tidx != self.rank:
                            _p2p_st_rel_sys_u32(peer_sig_addr, sig1)
                            _p2p_wait_acq_sys_u32(my_sig_addr, sig1)
                        cute.arch.barrier()

                        if bidx == 0 and tid < tail_count:
                            tboff = (tail_start + tid) * cutlass.Int64(2)
                            t_base = my_p + tail_2s_off + tid * cutlass.Int64(2)
                            t0 = t_local if cutlass.const_expr(self.rank == 0) else _p2p_ld_cg_u16(t_base)
                            t1 = t_local if cutlass.const_expr(self.rank == 1) else _p2p_ld_cg_u16(t_base + cutlass.Int64(16))
                            t2 = t_local if cutlass.const_expr(self.rank == 2) else _p2p_ld_cg_u16(t_base + cutlass.Int64(32))
                            t3 = t_local if cutlass.const_expr(self.rank == 3) else _p2p_ld_cg_u16(t_base + cutlass.Int64(48))
                            t4 = t0
                            t5 = t0
                            t6 = t0
                            t7 = t0
                            if cutlass.const_expr(self.world_size == 8):
                                t4 = t_local if cutlass.const_expr(self.rank == 4) else _p2p_ld_cg_u16(t_base + cutlass.Int64(64))
                                t5 = t_local if cutlass.const_expr(self.rank == 5) else _p2p_ld_cg_u16(t_base + cutlass.Int64(80))
                                t6 = t_local if cutlass.const_expr(self.rank == 6) else _p2p_ld_cg_u16(t_base + cutlass.Int64(96))
                                t7 = t_local if cutlass.const_expr(self.rank == 7) else _p2p_ld_cg_u16(t_base + cutlass.Int64(112))
                            _reduce_u16_with_opt_res(
                                self.world_size, out_ptr, res_ptr, tboff,
                                t0, t1, t2, t3, t4, t5, t6, t7, self.has_residual,
                            )

                        _rs_reduce_and_ag_push_tile_v4(
                            self.world_size,
                            self.rank,
                            True,
                            self.has_pre_addend,
                            inp_ptr,
                            pre_ptr,
                            out_ptr,
                            res_ptr,
                            my_p,
                            cutlass.Int64(0),
                            n_vec_0,
                            tile_slice_vecs,
                            slice_bytes,
                            cutlass.Int64(0),
                            idx0,
                            stride_vec,
                            self.has_residual,
                            b0 + s1_off, b1 + s1_off, b2 + s1_off, b3 + s1_off,
                            b4 + s1_off, b5 + s1_off, b6 + s1_off, b7 + s1_off,
                        )

                        sig2_0 = slot_ep * cutlass.Int32(2)
                        cute.arch.barrier()
                        if tidx < self.world_size:
                            if tidx != self.rank:
                                _p2p_st_rel_sys_u32(peer_sig_addr, sig2_0)
                                _p2p_wait_acq_sys_u32(my_sig_addr, sig2_0)
                            elif num_tiles == cutlass.Int64(1):
                                _p2p_st_cg_u32(ep_addr, slot_ep)
                        cute.arch.barrier()
                        if num_tiles == cutlass.Int64(1):
                            cute.arch.griddepcontrol_launch_dependents()

                        # Steady-state 3-slot rotating loop (tile 1..num_tiles-1):
                        # Overlap Stage 1(t) NVLink RS pushes into cur_rs_off with Stage 3(t-1)
                        # local AG->out copy from disjoint prev_ag_off before sig1(t).
                        tile_idx = cutlass.Int64(1)
                        cur_ep = slot_ep + cutlass.Int32(1)
                        prev_ag_off = s1_off
                        cur_rs_off = s2_off
                        cur_ag_off = s0_off
                        prev_t_boff = cutlass.Int64(0)
                        prev_n_vec = n_vec_0
                        while tile_idx < num_tiles:
                            t_start = tile_idx * tile_vecs
                            cur_n_vec = n_vec - t_start
                            if cur_n_vec > tile_vecs:
                                cur_n_vec = tile_vecs
                            if cur_n_vec < cutlass.Int64(0):
                                cur_n_vec = cutlass.Int64(0)
                            t_byte_off = t_start * cutlass.Int64(16)

                            _rs_push_tile_v4(
                                self.world_size,
                                self.rank,
                                True,
                                self.has_pre_addend,
                                inp_ptr,
                                pre_ptr,
                                t_byte_off,
                                cur_n_vec,
                                tile_slice_vecs,
                                slice_bytes,
                                idx0,
                                stride_vec,
                                b0 + cur_rs_off, b1 + cur_rs_off, b2 + cur_rs_off, b3 + cur_rs_off,
                                b4 + cur_rs_off, b5 + cur_rs_off, b6 + cur_rs_off, b7 + cur_rs_off,
                            )
                            _ag_copy_tile_v4(
                                self.world_size,
                                self.rank,
                                True,
                                my_b + prev_ag_off,
                                out_ptr,
                                res_ptr,
                                prev_t_boff,
                                prev_n_vec,
                                tile_slice_vecs,
                                slice_bytes,
                                cutlass.Int64(0),
                                idx0,
                                stride_vec,
                                self.has_residual,
                            )

                            cur_sig1 = cur_ep * cutlass.Int32(2) - cutlass.Int32(1)
                            cute.arch.barrier()
                            if tidx < self.world_size and tidx != self.rank:
                                _p2p_st_rel_sys_u32(peer_sig_addr, cur_sig1)
                                _p2p_wait_acq_sys_u32(my_sig_addr, cur_sig1)
                            cute.arch.barrier()

                            _rs_reduce_and_ag_push_tile_v4(
                                self.world_size,
                                self.rank,
                                True,
                                self.has_pre_addend,
                                inp_ptr,
                                pre_ptr,
                                out_ptr,
                                res_ptr,
                                my_b + cur_rs_off,
                                t_byte_off,
                                cur_n_vec,
                                tile_slice_vecs,
                                slice_bytes,
                                cutlass.Int64(0),
                                idx0,
                                stride_vec,
                                self.has_residual,
                                b0 + cur_ag_off, b1 + cur_ag_off, b2 + cur_ag_off, b3 + cur_ag_off,
                                b4 + cur_ag_off, b5 + cur_ag_off, b6 + cur_ag_off, b7 + cur_ag_off,
                            )

                            cur_sig2 = cur_ep * cutlass.Int32(2)
                            cute.arch.barrier()
                            if tidx < self.world_size:
                                if tidx != self.rank:
                                    _p2p_st_rel_sys_u32(peer_sig_addr, cur_sig2)
                                    _p2p_wait_acq_sys_u32(my_sig_addr, cur_sig2)
                                elif tile_idx + cutlass.Int64(1) == num_tiles:
                                    # Guarantee next call's starting slot ((final_ep + 1) & 1) does not
                                    # alias cur_ag_off (still being read during epilogue without post-barrier).
                                    final_ep = cur_ep
                                    next_slot_bit = (cur_ep + cutlass.Int32(1)) & cutlass.Int32(1)
                                    if cur_ag_off == cutlass.Int64(next_slot_bit) * slot_bytes:
                                        final_ep = cur_ep + cutlass.Int32(1)
                                    _p2p_st_cg_u32(ep_addr, final_ep)
                            cute.arch.barrier()
                            if tile_idx + cutlass.Int64(1) == num_tiles:
                                cute.arch.griddepcontrol_launch_dependents()

                            old_prev_ag = prev_ag_off
                            prev_ag_off = cur_ag_off
                            cur_ag_off = cur_rs_off
                            cur_rs_off = old_prev_ag
                            prev_t_boff = t_byte_off
                            prev_n_vec = cur_n_vec
                            tile_idx = tile_idx + cutlass.Int64(1)
                            cur_ep = cur_ep + cutlass.Int32(1)

                        # Epilogue: copy final tile's reduced peer slices from prev_ag_off to out_ptr.
                        _ag_copy_tile_v4(
                            self.world_size,
                            self.rank,
                            True,
                            my_b + prev_ag_off,
                            out_ptr,
                            res_ptr,
                            prev_t_boff,
                            prev_n_vec,
                            tile_slice_vecs,
                            slice_bytes,
                            cutlass.Int64(0),
                            idx0,
                            stride_vec,
                            self.has_residual,
                        )

                else:
                    # --- Path 4: 1-Stage Pull Fallback (when slot_bytes < 2 * n_bytes) ---
                    t_local = cutlass.Int32(0)
                    if bidx == 0 and tid < tail_count:
                        tboff = (tail_start + tid) * cutlass.Int64(2)
                        t_local = _load_inp_u16(inp_ptr, pre_ptr, tboff, self.has_pre_addend)
                        _p2p_st_cg_u16(my_p + tboff, t_local)

                    idx = idx0
                    while idx < n_vec:
                        boff = idx * cutlass.Int64(16)
                        v0, v1, v2, v3 = _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                        _p2p_st_cg_v4_u32(my_p + boff, v0, v1, v2, v3)
                        idx = idx + stride_vec
                    cute.arch.barrier()
                    if tidx < self.world_size:
                        if tidx != self.rank:
                            _p2p_st_rel_sys_u32(peer_sig_addr, sig1)
                            _p2p_wait_acq_sys_u32(my_sig_addr, sig1)
                        else:
                            _p2p_st_cg_u32(ep_addr, slot_ep)
                    cute.arch.barrier()
                    cute.arch.griddepcontrol_launch_dependents()
                    idx = idx0
                    while idx < n_vec:
                        boff = idx * cutlass.Int64(16)
                        a = (
                            _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                            if cutlass.const_expr(self.rank == 0)
                            else _p2p_ld_cg_v4_u32(p0 + boff)
                        )
                        b = (
                            _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                            if cutlass.const_expr(self.rank == 1)
                            else _p2p_ld_cg_v4_u32(p1 + boff)
                        )
                        c = a
                        d = a
                        e = a
                        f = a
                        g = a
                        h = a
                        if cutlass.const_expr(self.world_size >= 4):
                            c = (
                                _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                                if cutlass.const_expr(self.rank == 2)
                                else _p2p_ld_cg_v4_u32(p2 + boff)
                            )
                            d = (
                                _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                                if cutlass.const_expr(self.rank == 3)
                                else _p2p_ld_cg_v4_u32(p3 + boff)
                            )
                        if cutlass.const_expr(self.world_size == 8):
                            e = (
                                _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                                if cutlass.const_expr(self.rank == 4)
                                else _p2p_ld_cg_v4_u32(p4 + boff)
                            )
                            f = (
                                _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                                if cutlass.const_expr(self.rank == 5)
                                else _p2p_ld_cg_v4_u32(p5 + boff)
                            )
                            g = (
                                _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                                if cutlass.const_expr(self.rank == 6)
                                else _p2p_ld_cg_v4_u32(p6 + boff)
                            )
                            h = (
                                _load_inp_v4(inp_ptr, pre_ptr, boff, self.has_pre_addend)
                                if cutlass.const_expr(self.rank == 7)
                                else _p2p_ld_cg_v4_u32(p7 + boff)
                            )
                        q0, q1, q2, q3 = _reduce_v4_tree(self.world_size, a, b, c, d, e, f, g, h)
                        _store_v4_with_opt_res(out_ptr, res_ptr, boff, q0, q1, q2, q3, self.has_residual)
                        idx = idx + stride_vec

                    if bidx == 0 and tid < tail_count:
                        tboff = (tail_start + tid) * cutlass.Int64(2)
                        t0 = t_local if cutlass.const_expr(self.rank == 0) else _p2p_ld_cg_u16(p0 + tboff)
                        t1 = t_local if cutlass.const_expr(self.rank == 1) else _p2p_ld_cg_u16(p1 + tboff)
                        t2 = t0
                        t3 = t0
                        t4 = t0
                        t5 = t0
                        t6 = t0
                        t7 = t0
                        if cutlass.const_expr(self.world_size >= 4):
                            t2 = t_local if cutlass.const_expr(self.rank == 2) else _p2p_ld_cg_u16(p2 + tboff)
                            t3 = t_local if cutlass.const_expr(self.rank == 3) else _p2p_ld_cg_u16(p3 + tboff)
                        if cutlass.const_expr(self.world_size == 8):
                            t4 = t_local if cutlass.const_expr(self.rank == 4) else _p2p_ld_cg_u16(p4 + tboff)
                            t5 = t_local if cutlass.const_expr(self.rank == 5) else _p2p_ld_cg_u16(p5 + tboff)
                            t6 = t_local if cutlass.const_expr(self.rank == 6) else _p2p_ld_cg_u16(p6 + tboff)
                            t7 = t_local if cutlass.const_expr(self.rank == 7) else _p2p_ld_cg_u16(p7 + tboff)
                        _reduce_u16_with_opt_res(
                            self.world_size, out_ptr, res_ptr, tboff,
                            t0, t1, t2, t3, t4, t5, t6, t7, self.has_residual,
                        )

        n_sym = cute.sym_int()
        m_inp = fake_tensor(cutlass.BFloat16, (n_sym,), divisibility=1, leading_dim=0)
        m_out = fake_tensor(cutlass.BFloat16, (n_sym,), divisibility=1, leading_dim=0)
        m_res = fake_tensor(cutlass.BFloat16, (n_sym,), divisibility=1, leading_dim=0)
        m_pre = fake_tensor(cutlass.BFloat16, (n_sym,), divisibility=1, leading_dim=0)
        m_meta = fake_tensor(cutlass.Int64, (24,), divisibility=1, leading_dim=0)
        m_epoch = fake_tensor(cutlass.Int32, (n_ctas,), divisibility=1, leading_dim=0)
        return cute.compile(
            _Sm100P2pAllReduceKernel(
                world_size, rank, n_ctas, num_threads, protocol, has_residual, has_pre_addend
            ),
            m_inp,
            m_out,
            m_res,
            m_pre,
            m_meta,
            m_epoch,
            cutlass.Int64(0),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )

    compiled = load_or_compile_cute_aot(
        key_parts=(
            "sm100_p2p_allreduce_v6",
            world_size,
            rank,
            n_ctas,
            num_threads,
            protocol,
            int(has_residual),
            int(has_pre_addend),
        ),
        source_files=(
            Path(__file__),
            Path(__file__).with_name("cute_ptx_math.py"),
            Path(__file__).with_name("cute_ptx_mem.py"),
        ),
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=_build,
    )

    def _run(
        inp: torch.Tensor,
        out: torch.Tensor,
        res: torch.Tensor,
        pre: torch.Tensor,
        meta: torch.Tensor,
        epoch: torch.Tensor,
        slot_bytes: int,
    ) -> None:
        compiled(inp, out, res, pre, meta, epoch, int(slot_bytes))

    return _run


def _get_sm100_p2p_allreduce_runner(
    world_size: int,
    rank: int,
    n_ctas: int = SYMM_SM100_AR_CTAS,
    num_threads: int = SYMM_SM100_AR_THREADS,
    *,
    protocol: int = 0,
    has_residual: bool = False,
    has_pre_addend: bool = False,
) -> Callable[..., None]:
    key = (
        world_size,
        rank,
        n_ctas,
        num_threads,
        int(protocol),
        bool(has_residual),
        bool(has_pre_addend),
    )
    cache = _sm100_p2p_ar_cache()
    runner = cache.get(key)
    if runner is not None:
        return runner
    with _SM100_P2P_AR_LOCK:
        runner = cache.get(key)
        if runner is not None:
            return runner
        runner = _compile_sm100_p2p_allreduce_runner(
            world_size,
            rank,
            n_ctas,
            num_threads,
            protocol=int(protocol),
            has_residual=bool(has_residual),
            has_pre_addend=bool(has_pre_addend),
        )
        cache[key] = runner
        return runner


def p2p_allreduce_into(
    ring: SymmSlotRing,
    inp: torch.Tensor,
    out: torch.Tensor,
    elem_count: int,
    *,
    is_capturing: bool,
    residual: torch.Tensor | None = None,
    pre_addend: torch.Tensor | None = None,
) -> None:
    """Execute 0-ULP canonical BF16 binary-tree NVLink P2P AllReduce ``inp -> out``.

    When ``pre_addend`` is provided, fuses exact ``bf16(inp + pre_addend)`` BEFORE pushing
    to peers with 0-ULP parity against ``p2p_allreduce_into(inp + pre_addend, out)``.
    When ``residual`` is provided, fuses exact ``out = bf16(tree_reduce(...) + residual)``
    into the epilogue store with 0-ULP parity against ``torch.add(allreduce_out, residual)``.

    On SM100 (B200) with monotonic-epoch ring metadata, launches a single PDL-enabled
    CuTe DSL kernel using 256-bit 1-stage unicast P2P push + local L2 tree reduction
    (small/medium payloads with 1x/2x register caching),
    2-stage unicast RS+AG (large payloads at ``world_size >= 4``), in-kernel pipelined
    multi-tile AllReduce, or 1-stage pull fallback when ``slot_bytes`` is tight,
    dynamically alternating slots 0 and 1 on GPU with zero post-barrier in both eager
    and CUDA Graph modes.
    """
    if elem_count == 0:
        return
    pool = ring.pool
    if pool.world_size not in (2, 4, 8):
        raise ValueError(
            f"p2p_allreduce_into requires world_size in (2, 4, 8), got {pool.world_size}"
        )
    has_residual = residual is not None
    if has_residual:
        if (
            residual.dtype is not inp.dtype
            or residual.device != inp.device
            or int(residual.numel()) < elem_count
        ):
            raise RuntimeError(
                "p2p_allreduce_into residual must match inp dtype/device and have >= elem_count elements"
            )
    has_pre_addend = pre_addend is not None
    if has_pre_addend:
        if (
            pre_addend.dtype is not inp.dtype
            or pre_addend.device != inp.device
            or int(pre_addend.numel()) < elem_count
        ):
            raise RuntimeError(
                "p2p_allreduce_into pre_addend must match inp dtype/device and have >= elem_count elements"
            )
    meta_ptrs = getattr(ring, "meta_ptrs_dev", None)
    epoch_dev = getattr(ring, "epoch_dev", None)
    # Protocol selection MUST depend only on collective-invariant properties
    # (never rank-local pointer alignment), otherwise ranks could diverge between
    # monotonic-epoch and legacy signal pads and deadlock.
    if (
        meta_ptrs is not None
        and epoch_dev is not None
        and ring.num_slots >= SYMM_NUM_SLOTS
        and is_sm100(inp.device)
        and (
            ring.slot_bytes >= elem_count * 2
            or ring.slot_bytes >= (2 * pool.world_size + 2) * SYMM_SLOT_ALIGN_BYTES
        )
    ):
        protocol = _select_sm100_p2p_protocol(pool.world_size, elem_count, ring.slot_bytes)
        align_mask = 31 if protocol == 0 else 15
        inp_1d = inp.contiguous().view(-1) if not inp.is_contiguous() else inp.view(-1)
        if int(inp_1d.numel()) != elem_count:
            inp_1d = inp_1d[:elem_count]
        if (inp_1d.data_ptr() & align_mask) != 0:
            inp_1d = inp_1d.clone()
        out_1d = out.view(-1)
        if int(out_1d.numel()) != elem_count:
            out_1d = out_1d[:elem_count]
        unaligned_out = (out_1d.data_ptr() & align_mask) != 0
        run_out = (
            torch.empty((elem_count,), dtype=out_1d.dtype, device=out_1d.device)
            if unaligned_out
            else out_1d
        )
        if has_residual:
            res_1d = residual.contiguous().view(-1) if not residual.is_contiguous() else residual.view(-1)
            if int(res_1d.numel()) != elem_count:
                res_1d = res_1d[:elem_count]
            if (res_1d.data_ptr() & align_mask) != 0:
                res_1d = res_1d.clone()
        else:
            res_1d = run_out
        if has_pre_addend:
            pre_1d = pre_addend.contiguous().view(-1) if not pre_addend.is_contiguous() else pre_addend.view(-1)
            if int(pre_1d.numel()) != elem_count:
                pre_1d = pre_1d[:elem_count]
            if (pre_1d.data_ptr() & align_mask) != 0:
                pre_1d = pre_1d.clone()
        else:
            pre_1d = inp_1d
        dev_idx = _resolve_dev_idx(inp_1d.device)
        if torch.cuda.current_device() != dev_idx:
            torch.cuda.set_device(dev_idx)
        num_threads = SYMM_SM100_AR_P3_THREADS if protocol == 3 else SYMM_SM100_AR_THREADS
        _get_sm100_p2p_allreduce_runner(
            pool.world_size,
            pool.rank,
            num_threads=num_threads,
            protocol=protocol,
            has_residual=has_residual,
            has_pre_addend=has_pre_addend,
        )(inp_1d, run_out, res_1d, pre_1d, meta_ptrs, epoch_dev, ring.slot_bytes)
        if unaligned_out:
            out_1d.copy_(run_out)
        return

    slot = ring.next_slot(is_capturing=is_capturing)
    inp_1d = (inp if inp.is_contiguous() else inp.contiguous()).view(-1)[:elem_count]
    out_1d = out.view(-1)[:elem_count]
    local_dst = ring.local_view(slot, (elem_count,), torch.bfloat16)
    if has_pre_addend:
        pre_1d = pre_addend.contiguous().view(-1)[:elem_count]
        torch.add(inp_1d, pre_1d, out=local_dst)
    else:
        local_dst.copy_(inp_1d)
    p2p_reduce_slot_into(ring, slot, out_1d, 1, elem_count, is_capturing=is_capturing)
    if has_residual:
        res_1d = residual.contiguous().view(-1)[:elem_count]
        torch.add(out_1d, res_1d, out=out_1d)


def bounded_all_gather_fallback(
    out_2d: torch.Tensor,
    *,
    m: int,
    n: int,
    world_size: int,
    group: Any,
    chunk_rows: int | None = None,
    small_m_threshold: int = SMALL_M_THRESHOLD,
    max_comm_bytes: int = DEFAULT_MAX_COMM_BYTES,
    all_gather_fn: Callable[..., Any] | None = None,
    reduce_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> None:
    """Fallback byte-exact ``dist.all_gather_single`` + canonical BF16 tree reduction."""
    ag_fn = _ALL_GATHER_FN if all_gather_fn is None else all_gather_fn
    rd_fn = launch_tree_reduce if reduce_fn is None else reduce_fn
    if m <= small_m_threshold:
        gathered = torch.empty((world_size, m, n), dtype=torch.bfloat16, device=out_2d.device)
        ag_fn(gathered, out_2d, group=group)
        rd_fn(gathered, out_2d)
        return

    comm_rows = compute_bounded_comm_chunk_rows(
        m,
        n,
        world_size,
        chunk_rows=chunk_rows,
        max_comm_bytes=max_comm_bytes,
        small_m_threshold=small_m_threshold,
    )
    gathered_buf = torch.empty(
        (world_size, comm_rows, n),
        dtype=torch.bfloat16,
        device=out_2d.device,
    )
    for r0 in range(0, m, comm_rows):
        r1 = min(m, r0 + comm_rows)
        chunk_m = r1 - r0
        if chunk_m == comm_rows:
            g_chunk = gathered_buf
        else:
            g_chunk = gathered_buf.view(-1)[: world_size * chunk_m * n].view(
                world_size, chunk_m, n
            )
        ag_fn(g_chunk, out_2d[r0:r1], group=group)
        rd_fn(g_chunk, out_2d[r0:r1])


__all__ = [
    "DEFAULT_MAX_CHUNK_ROWS",
    "DEFAULT_MAX_COMM_BYTES",
    "DEFAULT_SYMM_MAX_BYTES",
    "SMALL_M_THRESHOLD",
    "SYMM_1SHOT_MAX_ELEMS",
    "SYMM_GRAPH_SLOT",
    "SYMM_MAX_1SHOT_CTAS",
    "SYMM_MONO_SIG_OFFSET_BYTES",
    "SYMM_NUM_SLOTS",
    "SYMM_SIG_BF16_ELEMS",
    "SYMM_SIG_BYTES",
    "SYMM_SIG_INT32_WORDS",
    "SYMM_SLOT_ALIGN_BYTES",
    "SYMM_SLOT_ALIGN_ELEMS",
    "SYMM_SM100_AR_CTAS",
    "SYMM_SM100_AR_THREADS",
    "SymmP2PPool",
    "SymmSlotRing",
    "align_up",
    "bounded_all_gather_fallback",
    "canonical_bf16_tree_reduce",
    "canonical_tree_reduce_kernel",
    "compute_bounded_comm_chunk_rows",
    "compute_symm_chunk_rows",
    "launch_tree_reduce",
    "load_and_reduce_bf16_tree",
    "load_and_reduce_tree",
    "p2p_allreduce_into",
    "p2p_reduce_slot_into",
    "p2p_sys_barrier",
    "p2p_tree_reduce_kernel",
    "pad8",
]
