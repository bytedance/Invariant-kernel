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

from .arch import cute_compile_options, is_sm100, sm_count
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


_FABRIC_PROBE_LOCK = threading.Lock()
_FABRIC_PROBE_CACHE: dict[tuple[int, int, int], bool] = {}
_FABRIC_PROBE_SEQ: int = 0


def _probe_fabric_mnnvl_group(
    pg: Any,
    device: torch.device,
    world_size: int,
    *,
    store: Any,
    global_ranks: list[int],
    pg_rank: int,
) -> bool:
    """Return True iff every rank in ``pg`` can share VMM allocations via ``CU_MEM_HANDLE_TYPE_FABRIC``."""
    global _FABRIC_PROBE_SEQ
    if world_size <= 1 or world_size > 16 or device.type != "cuda":
        return False
    dev_idx = _resolve_dev_idx(device)
    cache_key = (id(pg), dev_idx, int(world_size))
    with _FABRIC_PROBE_LOCK:
        cached = _FABRIC_PROBE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        _FABRIC_PROBE_SEQ += 1
        probe_seq = _FABRIC_PROBE_SEQ
    lib: Any = None
    local_hdl = ctypes.c_uint64(0)
    local_ok = False
    fab_hex = ""
    my_uuid_hex = ""
    try:
        with torch.cuda.device(device):
            torch.cuda.current_stream(device)
            lib = _get_libcuda()
            vmm_sup = ctypes.c_int(0)
            fab_sup = ctypes.c_int(0)
            rc_v = int(lib.cuDeviceGetAttribute(ctypes.byref(vmm_sup), _VMM_ATTR_VMM_SUPPORTED, int(dev_idx)))
            rc_f = int(lib.cuDeviceGetAttribute(ctypes.byref(fab_sup), _VMM_ATTR_FABRIC_HANDLE_SUPPORTED, int(dev_idx)))
            uuid_buf = (ctypes.c_ubyte * 16)()
            rc_u = int(lib.cuDeviceGetUuid(ctypes.byref(uuid_buf), int(dev_idx)))
            if rc_v == 0 and vmm_sup.value == 1 and rc_f == 0 and fab_sup.value == 1 and rc_u == 0:
                my_uuid_hex = bytes(uuid_buf).hex()
                prop = _CUmemAllocationProp(
                    type=_VMM_ALLOC_TYPE_PINNED,
                    requestedHandleTypes=_VMM_HANDLE_TYPE_FABRIC,
                    location_type=_VMM_LOC_TYPE_DEVICE,
                    location_id=int(dev_idx),
                )
                gran = ctypes.c_size_t(0)
                if int(lib.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0)) == 0 and gran.value > 0:
                    sz = int(gran.value)
                    if int(lib.cuMemCreate(ctypes.byref(local_hdl), ctypes.c_size_t(sz), ctypes.byref(prop), ctypes.c_uint64(0))) == 0 and local_hdl.value:
                        fbuf = (ctypes.c_ubyte * _VMM_FABRIC_HANDLE_BYTES)()
                        if int(lib.cuMemExportToShareableHandle(ctypes.byref(fbuf), local_hdl, _VMM_HANDLE_TYPE_FABRIC, ctypes.c_uint64(0))) == 0:
                            fab_hex = bytes(fbuf).hex()
                            local_ok = True
    except Exception:
        local_ok = False

    probe_key = f"invrl_symm_fab_probe/{min(global_ranks)}/{len(global_ranks)}/{probe_seq}"
    all_local_ok = _collective_all_ok(pg, device, local_ok)
    import_ok = False
    if all_local_ok and lib is not None:
        try:
            store.set(f"{probe_key}/{pg_rank}", f"{my_uuid_hex}|{fab_hex}".encode("utf-8"))
            uuids: set[str] = set()
            peer_hexes: list[str] = []
            for r_i in range(world_size):
                raw = store.get(f"{probe_key}/{r_i}")
                txt = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                u_part, sep, f_part = txt.partition("|")
                if not sep or len(u_part) != 32 or len(f_part) != _VMM_FABRIC_HANDLE_BYTES * 2:
                    break
                uuids.add(u_part)
                peer_hexes.append(f_part)
            else:
                if len(uuids) == world_size:
                    # Verify real import from farthest peer (crosses node boundary when multi-node).
                    peer_r = (pg_rank + world_size // 2) % world_size
                    pbuf = (ctypes.c_ubyte * _VMM_FABRIC_HANDLE_BYTES).from_buffer_copy(bytes.fromhex(peer_hexes[peer_r]))
                    imp_h = ctypes.c_uint64(0)
                    with torch.cuda.device(device):
                        rc_imp = int(lib.cuMemImportFromShareableHandle(ctypes.byref(imp_h), ctypes.byref(pbuf), _VMM_HANDLE_TYPE_FABRIC))
                        if rc_imp == 0 and imp_h.value:
                            import_ok = True
                            lib.cuMemRelease(imp_h)
        except Exception:
            import_ok = False

    # Wait for all ranks to finish importing before releasing local probe allocations.
    res = _collective_all_ok(pg, device, import_ok)
    if local_hdl.value and lib is not None:
        try:
            with torch.cuda.device(device):
                lib.cuMemRelease(local_hdl)
        except Exception:
            pass
    with _FABRIC_PROBE_LOCK:
        _FABRIC_PROBE_CACHE[cache_key] = res
        try:
            weakref.finalize(pg, _FABRIC_PROBE_CACHE.pop, cache_key, None)
        except TypeError:
            pass
    return res


def _classify_process_group_locality(pg: Any, device: torch.device, world_size: int) -> tuple[bool, bool]:
    """Return ``(p2p_supported, is_cross_host_fabric)`` for ``pg``."""
    get_backend = getattr(_symm_mem, "get_backend", None)
    if callable(get_backend):
        try:
            if get_backend(device) == "NVSHMEM":
                return True, False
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
    # — always verify locality via the PG TCPStore host identity / fabric check.
    if dev_cnt <= 0 or (global_world_size <= dev_cnt and world_size <= dev_cnt):
        return True, False

    c10d_mod = getattr(dist, "distributed_c10d", None)
    get_store = getattr(c10d_mod, "_get_process_group_store", None) if c10d_mod is not None else None
    if not callable(get_store):
        return False, False
    try:
        store = get_store(pg)
    except Exception:
        store = None
    if store is None:
        return False, False

    try:
        pg_rank = int(dist.get_rank(pg))
        global_ranks = [int(dist.get_global_rank(pg, r)) for r in range(world_size)]
    except Exception:
        return False, False

    if not (0 <= pg_rank < len(global_ranks)):
        return False, False
    my_global_rank = global_ranks[pg_rank]
    my_host_id = _local_host_identity()
    try:
        store.set(f"invrl_symm_host_id/{my_global_rank}", my_host_id)
        host_ids: set[bytes] = set()
        for gr in global_ranks:
            raw = store.get(f"invrl_symm_host_id/{gr}")
            host_ids.add(raw.encode("utf-8") if isinstance(raw, str) else bytes(raw))
    except Exception:
        return False, False
    if len(host_ids) == 1 and b"" not in host_ids:
        return True, False
    if _probe_fabric_mnnvl_group(
        pg, device, world_size, store=store, global_ranks=global_ranks, pg_rank=pg_rank,
    ):
        return True, True
    return False, False


_LAST_PG_CROSS_HOST: dict[tuple[int, int, int], bool] = {}


def _is_intra_node_process_group(pg: Any, device: torch.device, world_size: int) -> bool:
    """Return True iff every rank in `pg` can safely share CUDA IPC / VMM / Fabric / SymmMem."""
    ok, is_cross_host = _classify_process_group_locality(pg, device, world_size)
    if ok:
        _LAST_PG_CROSS_HOST[(id(pg), _resolve_dev_idx(device), int(world_size))] = bool(is_cross_host)
    return ok


# ---------------------------------------------------------------------------
# CUDA Driver VMM POSIX-FD Peer Pool (Ray single-GPU CUDA_VISIBLE_DEVICES)
# ---------------------------------------------------------------------------

_VMM_HANDLE_TYPE_POSIX_FD: int = 0x1
_VMM_HANDLE_TYPE_FABRIC: int = 0x8
_VMM_FABRIC_HANDLE_BYTES: int = 64
_VMM_ATTR_VMM_SUPPORTED: int = 102
_VMM_ATTR_POSIX_FD_SUPPORTED: int = 103
_VMM_ATTR_FABRIC_HANDLE_SUPPORTED: int = 128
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
            # Keep _dlpack_pins alive so PyTorch's tensor_fromDLPackImpl deleter never reads freed DLManagedTensor structs.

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
        use_fabric: bool = False,
    ) -> tuple["_PosixVmmSymmHandle | None", torch.Tensor | None]:
        """Collectively allocate & map VMM POSIX-FD (intra-node) or Fabric (NVL72 MNNVL) memory across ``pg``."""
        max_ws = 16 if use_fabric else 8
        if world_size <= 1 or world_size > max_ws or device.type != "cuda":
            return None, None
        dev_idx = _resolve_dev_idx(device)
        handle_type = _VMM_HANDLE_TYPE_FABRIC if use_fabric else _VMM_HANDLE_TYPE_POSIX_FD
        handle_attr = _VMM_ATTR_FABRIC_HANDLE_SUPPORTED if use_fabric else _VMM_ATTR_POSIX_FD_SUPPORTED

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
                            ctypes.byref(fd_sup), handle_attr, int(dev_idx)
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
                            requestedHandleTypes=handle_type,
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
                    if (use_fabric and len(uuids) == world_size) or (len(hosts) == 1 and len(uuids) == world_size):
                        host_uuid_ok = True
            except Exception:
                host_uuid_ok = False

        if not _collective_all_ok(pg, device, host_uuid_ok):
            return None, None

        # Phase 2: Create local VMM physical allocation (payload + 4 KiB signal pad) & export handle.
        sig_offset = align_up(int(alloc_bytes), 4096)
        vmm_bytes = align_up(sig_offset + _VMM_SIG_BYTES, gran_bytes)
        local_hdl = ctypes.c_uint64(0)
        local_fd = ctypes.c_int(-1)
        local_fab = (ctypes.c_ubyte * _VMM_FABRIC_HANDLE_BYTES)()
        alloc_ok = False
        try:
            with torch.cuda.device(device):
                prop = _CUmemAllocationProp(
                    type=_VMM_ALLOC_TYPE_PINNED,
                    requestedHandleTypes=handle_type,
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
                    if use_fabric:
                        rc_e = int(
                            lib.cuMemExportToShareableHandle(
                                ctypes.byref(local_fab),
                                local_hdl,
                                handle_type,
                                ctypes.c_uint64(0),
                            )
                        )
                        if rc_e == 0:
                            alloc_ok = True
                    else:
                        rc_e = int(
                            lib.cuMemExportToShareableHandle(
                                ctypes.byref(local_fd),
                                local_hdl,
                                handle_type,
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

        # Phase 3: Exchange POSIX FDs (Unix socket) or Fabric handles (TCPStore) and map all peers RW.
        peer_fds: list[int] | None = None
        peer_fabs: list[bytes] | None = None
        handles: list[int] = [0] * world_size
        vas: list[int] = [0] * world_size
        dlpack_pins: list[Any] = []
        peer_u8_list: list[torch.Tensor] = []
        map_ok = False
        try:
            if use_fabric:
                store.set(f"{sess_key}/fab/{rank}", bytes(local_fab).hex().encode("utf-8"))
                tmp_fabs: list[bytes] = []
                for r_i in range(world_size):
                    raw_f = store.get(f"{sess_key}/fab/{r_i}")
                    hx = raw_f.decode("utf-8") if isinstance(raw_f, bytes) else str(raw_f)
                    fb = bytes.fromhex(hx)
                    if len(fb) != _VMM_FABRIC_HANDLE_BYTES:
                        raise RuntimeError(f"invalid fabric handle length={len(fb)} rank={r_i}")
                    tmp_fabs.append(fb)
                peer_fabs = tmp_fabs
                ready_to_map = True
            else:
                peer_fds = _exchange_vmm_fds_star(store, sess_key, rank, world_size, int(local_fd.value))
                ready_to_map = peer_fds is not None and len(peer_fds) == world_size
            if ready_to_map:
                with torch.cuda.device(device):
                    desc = _CUmemAccessDesc(
                        location_type=_VMM_LOC_TYPE_DEVICE,
                        location_id=int(dev_idx),
                        flags=_VMM_ACCESS_PROT_RW,
                    )
                    for r_i in range(world_size):
                        if r_i == rank:
                            h_val = int(local_hdl.value)
                        elif use_fabric:
                            assert peer_fabs is not None
                            pbuf = (ctypes.c_ubyte * _VMM_FABRIC_HANDLE_BYTES).from_buffer_copy(peer_fabs[r_i])
                            imp_h = ctypes.c_uint64(0)
                            rc_i = int(
                                lib.cuMemImportFromShareableHandle(
                                    ctypes.byref(imp_h),
                                    ctypes.byref(pbuf),
                                    _VMM_HANDLE_TYPE_FABRIC,
                                )
                            )
                            if rc_i != 0 or not imp_h.value:
                                raise RuntimeError(f"cuMemImportFromShareableHandle(fabric) failed rc={rc_i}")
                            h_val = int(imp_h.value)
                        else:
                            assert peer_fds is not None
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
SYMM_SIG_BYTES: int = 8192  # [0:2048) legacy 1-shot; [2048:8192) SM100 monotonic-epoch (up to 152 CTAs * 8 ranks)
SYMM_MONO_SIG_OFFSET_BYTES: int = 2048
SYMM_SM100_AR_CTAS: int = 152
SYMM_SM100_AR_THREADS: int = 512
SYMM_SM100_AR_P3_THREADS: int = 512
SYMM_P3_2SLOT_SIG_BYTES: int = 16384  # [2048:8192) sig1/sig2, [8192:8256) s1_free, [8256:8260) done_cnt
SYMM_P3_2SLOT_MAX_SLOT_BYTES: int = ((40 * 1024 * 1024 - SYMM_P3_2SLOT_SIG_BYTES) // (2 * SYMM_SLOT_ALIGN_BYTES)) * SYMM_SLOT_ALIGN_BYTES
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
        is_cross_host: bool = False,
    ) -> None:
        self._pg_ref = weakref.ref(pg)
        self.group_key = group_key
        self.device = device
        self.dev_idx = _resolve_dev_idx(device)
        self.world_size = int(world_size)
        self.tag = tag
        self.is_cross_host = bool(is_cross_host)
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
        self._retired_dlpack_pins: list[Any] = []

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

    @property
    def is_vmm(self) -> bool:
        return isinstance(self._hdl, _PosixVmmSymmHandle)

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
        prefer_vmm: bool = False,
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
                if not pool.ensure_capacity(needed_bytes, max_bytes=max_bytes, prefer_vmm=prefer_vmm):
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
                if not pool.ensure_capacity(needed_bytes, max_bytes=max_bytes, prefer_vmm=prefer_vmm):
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
            dev_obj = torch.device("cuda", int(dev_idx))
            if not _is_intra_node_process_group(pg, dev_obj, world_size):
                return None
            is_cross_host = bool(_LAST_PG_CROSS_HOST.pop((id(pg), int(dev_idx), int(world_size)), False))

            reg_key = (group_name, dev_idx, tag)
            pool = cls._REGISTRY.get(reg_key)
            if pool is None or pool._pg_ref() is not pg or pool.world_size != world_size:
                pool = cls(pg, group_name, device, world_size, tag=tag, is_cross_host=is_cross_host)
                cls._REGISTRY[reg_key] = pool
            cls._FAST_CACHE[fast_key] = pool

            if pool.unsupported:
                return None
            if pool.capacity_bytes < needed_bytes or pool._buf is None:
                if not pool.ensure_capacity(needed_bytes, max_bytes=max_bytes, prefer_vmm=prefer_vmm):
                    return None
            return pool

    def ensure_capacity(
        self,
        needed_bytes: int,
        *,
        max_bytes: int | None = None,
        prefer_vmm: bool = False,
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
                self._retired_dlpack_pins.append(old_hdl._dlpack_pins)
                old_hdl.close()

        # Under Ray single-GPU `CUDA_VISIBLE_DEVICES=<1 GPU>` (`dev_cnt < world_size`),
        # PyTorch's default `CUDASymmetricMemoryAllocator::rendezvous` rejects all ranks
        # with "detected allocations from overlapping devices" because every rank reports
        # logical `device_idx == 0`. Use CUDA Driver VMM `POSIX_FILE_DESCRIPTOR` mapping
        # directly when backend is not NVSHMEM and `0 < dev_cnt < world_size`.
        dev_cnt = int(torch.cuda.device_count())
        use_vmm_fabric = bool(self.is_cross_host)
        use_vmm_posix = False
        if not use_vmm_fabric and (prefer_vmm or (dev_cnt > 0 and self.world_size > dev_cnt)):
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

        if use_vmm_fabric or use_vmm_posix:
            vmm_hdl, vmm_buf = _PosixVmmSymmHandle.create(
                pg,
                self.device,
                alloc_bytes,
                self.world_size,
                group_key=self.group_key,
                tag=self.tag,
                generation=self.generation + 1,
                use_fabric=use_vmm_fabric,
            )
            if vmm_hdl is not None and vmm_buf is not None:
                buf = vmm_buf
                hdl = vmm_hdl
                rank = vmm_hdl.rank
                ptrs_dev = torch.tensor(vmm_hdl.buffer_ptrs, dtype=torch.int64, device=self.device)
                peer_u8 = vmm_hdl._peer_u8
            elif prefer_vmm and not use_vmm_fabric and dev_cnt > 0 and self.world_size <= dev_cnt:
                # Unanimous fallback to _symm_mem when explicit VMM POSIX-FD isn't available intra-node.
                use_vmm_posix = False
            else:
                self.unsupported = True
                return False

        if not use_vmm_fabric and not use_vmm_posix:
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
        allow_2slot: bool = False,
    ) -> None:
        min_slots = 2 if allow_2slot else 3
        if num_slots < min_slots:
            raise ValueError(f"SymmSlotRing requires at least {min_slots} slots, got {num_slots}")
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
        self._sm100_ar_fast = None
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
    torch.cuda.set_device(output.device)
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
            ld_global_cs_v4_u32 as _p2p_ld_v4_u32,
            ld_global_v4_u64 as _p2p_ld_v4_u64,
            st_global_cg_u16 as _p2p_st_cg_u16,
            st_global_cg_u32 as _p2p_st_cg_u32,
            st_global_cg_v4_u32 as _p2p_st_cg_v4_u32,
            st_global_cg_v4_u64 as _p2p_st_cg_v4_u64,
            st_global_u16 as _p2p_st_u16,
            st_global_cs_v4_u32 as _p2p_st_v4_u32,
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
                while idx + stride_vec < tile_slice_vecs and peer_g_base + idx + stride_vec < cur_n_vec:
                    g0 = peer_g_base + idx
                    g1 = g0 + stride_vec
                    a0, a1, a2, a3 = _load_inp_v4(
                        inp_ptr, pre_ptr, t_byte_off + g0 * cutlass.Int64(16), has_pre_c
                    )
                    b0, b1, b2, b3 = _load_inp_v4(
                        inp_ptr, pre_ptr, t_byte_off + g1 * cutlass.Int64(16), has_pre_c
                    )
                    _p2p_st_cg_v4_u32(peer_p + dst_base + idx * cutlass.Int64(16), a0, a1, a2, a3)
                    _p2p_st_cg_v4_u32(peer_p + dst_base + (idx + stride_vec) * cutlass.Int64(16), b0, b1, b2, b3)
                    idx = idx + stride_vec * cutlass.Int64(2)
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
                while idx + stride_vec < tile_slice_vecs and peer_g_base + idx + stride_vec < cur_n_vec:
                    g0 = peer_g_base + idx
                    g1 = g0 + stride_vec
                    bo0 = g0 * cutlass.Int64(16)
                    bo1 = g1 * cutlass.Int64(16)
                    if cutlass.const_expr(compact_c):
                        p0_0, p0_1, p0_2, p0_3 = _p2p_ld_cg_v4_u32(src_base + idx * cutlass.Int64(16))
                        p1_0, p1_1, p1_2, p1_3 = _p2p_ld_cg_v4_u32(src_base + (idx + stride_vec) * cutlass.Int64(16))
                    else:
                        p0_0, p0_1, p0_2, p0_3 = _p2p_ld_cg_v4_u32(my_ag_p + gather_off + bo0)
                        p1_0, p1_1, p1_2, p1_3 = _p2p_ld_cg_v4_u32(my_ag_p + gather_off + bo1)
                    _store_v4_with_opt_res(out_ptr, res_ptr, t_byte_off + bo0, p0_0, p0_1, p0_2, p0_3, has_res_c)
                    _store_v4_with_opt_res(out_ptr, res_ptr, t_byte_off + bo1, p1_0, p1_1, p1_2, p1_3, has_res_c)
                    idx = idx + stride_vec * cutlass.Int64(2)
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
                    cluster=(2, 1, 1),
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
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=(
            "sm100_p2p_allreduce_v8_t512",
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
        compile_options=cute_compile_options("--enable-tvm-ffi"),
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


def _sm100_ar_ctas_for_device(device: torch.device, *, is_cross_host: bool = False) -> int:
    """Use 1-CTA/SM wave on single-node (148 on B200) and 128 CTAs on cross-host MNNVL."""
    n_sm = int(sm_count(device))
    if is_cross_host:
        return min(128, n_sm) if n_sm >= 64 else min(SYMM_SM100_AR_CTAS, 64)
    if n_sm >= 64:
        return min(SYMM_SM100_AR_CTAS, n_sm)
    return min(SYMM_SM100_AR_CTAS, 64)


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
    n_ctas_override: int | None = None,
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
    torch.cuda.set_device(inp.device)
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
    if (
        residual is None
        and pre_addend is None
        and getattr(ring, "meta_ptrs_dev", None) is not None
        and getattr(ring, "epoch_dev", None) is not None
        and ring.num_slots >= SYMM_NUM_SLOTS
        and inp.is_contiguous()
        and out.is_contiguous()
        and inp.ndim >= 1
        and out.ndim >= 1
        and inp.numel() == elem_count
        and out.numel() == elem_count
    ):
        is_b = getattr(ring, "_sm100_ar_is_sm100", None)
        if is_b is None:
            is_b = bool(is_sm100(inp.device))
            ring._sm100_ar_is_sm100 = is_b  # type: ignore[attr-defined]
        if is_b and (
            ring.slot_bytes >= elem_count * 2
            or ring.slot_bytes >= (2 * pool.world_size + 2) * SYMM_SLOT_ALIGN_BYTES
        ):
            protocol = _select_sm100_p2p_protocol(pool.world_size, elem_count, ring.slot_bytes)
            align_mask = 31 if protocol == 0 else 15
            n_ctas = (
                _sm100_ar_ctas_for_device(inp.device, is_cross_host=bool(getattr(pool, "is_cross_host", False)))
                if n_ctas_override is None
                else int(n_ctas_override)
            )
            if n_ctas <= 0 or n_ctas > SYMM_SM100_AR_CTAS:
                raise ValueError(f"n_ctas_override must be in [1, {SYMM_SM100_AR_CTAS}], got {n_ctas}")
            bound_ctas = getattr(ring, "_sm100_ar_bound_ctas", None)
            if bound_ctas is not None and bound_ctas != n_ctas:
                raise ValueError(
                    f"SymmSlotRing already bound to n_ctas={bound_ctas}; use a distinct ring tag for n_ctas={n_ctas}"
                )
            if (inp.data_ptr() & align_mask) == 0 and (out.data_ptr() & align_mask) == 0:
                runners = getattr(ring, "_sm100_ar_fast", None)
                if runners is None:
                    runners = {}
                    ring._sm100_ar_fast = runners  # type: ignore[attr-defined]
                entry = runners.get((protocol, n_ctas))
                if entry is None:
                    p3_threads = 1024 if bool(getattr(pool, "is_cross_host", False)) else SYMM_SM100_AR_P3_THREADS
                    num_threads = p3_threads if protocol == 3 else SYMM_SM100_AR_THREADS
                    fn = _get_sm100_p2p_allreduce_runner(
                        pool.world_size,
                        pool.rank,
                        n_ctas=n_ctas,
                        num_threads=num_threads,
                        protocol=protocol,
                        has_residual=False,
                        has_pre_addend=False,
                    )
                    ep_t = ring.epoch_dev
                    ep_v = ep_t if ep_t.shape[0] == n_ctas else ep_t[:n_ctas]
                    entry = (fn, ep_v)
                    runners[(protocol, n_ctas)] = entry
                    ring._sm100_ar_bound_ctas = n_ctas  # type: ignore[attr-defined]
                fn, ep_v = entry
                dev_idx = inp.device.index
                if dev_idx is not None and torch.cuda.current_device() != dev_idx:
                    torch.cuda.set_device(dev_idx)
                i1 = inp if inp.ndim == 1 else inp.view(-1)
                o1 = out if out.ndim == 1 else out.view(-1)
                fn(i1, o1, o1, i1, ring.meta_ptrs_dev, ep_v, ring.slot_bytes)
                return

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
        n_ctas = (
            _sm100_ar_ctas_for_device(inp.device, is_cross_host=bool(getattr(pool, "is_cross_host", False)))
            if n_ctas_override is None
            else int(n_ctas_override)
        )
        if n_ctas <= 0 or n_ctas > SYMM_SM100_AR_CTAS:
            raise ValueError(f"n_ctas_override must be in [1, {SYMM_SM100_AR_CTAS}], got {n_ctas}")
        bound_ctas = getattr(ring, "_sm100_ar_bound_ctas", None)
        if bound_ctas is not None and bound_ctas != n_ctas:
            raise ValueError(
                f"SymmSlotRing already bound to n_ctas={bound_ctas}; use a distinct ring tag for n_ctas={n_ctas}"
            )
        ring._sm100_ar_bound_ctas = n_ctas  # type: ignore[attr-defined]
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
        ep_v = epoch_dev if epoch_dev.shape[0] == n_ctas else epoch_dev[:n_ctas]
        p3_threads = 1024 if bool(getattr(pool, "is_cross_host", False)) else SYMM_SM100_AR_P3_THREADS
        num_threads = p3_threads if protocol == 3 else SYMM_SM100_AR_THREADS
        _get_sm100_p2p_allreduce_runner(
            pool.world_size,
            pool.rank,
            n_ctas=n_ctas,
            num_threads=num_threads,
            protocol=protocol,
            has_residual=has_residual,
            has_pre_addend=has_pre_addend,
        )(inp_1d, run_out, res_1d, pre_1d, meta_ptrs, ep_v, ring.slot_bytes)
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


_AR_OVERLAP_STREAMS: dict[int, torch.cuda.Stream] = {}
_AR_OVERLAP_EVENTS: dict[int, tuple[torch.cuda.Event, list[torch.cuda.Event], torch.cuda.Event]] = {}


def _get_ar_overlap_ctx(
    device: torch.device,
    num_chunks: int,
) -> tuple[torch.cuda.Stream, torch.cuda.Event, list[torch.cuda.Event], torch.cuda.Event]:
    dev_idx = _resolve_dev_idx(device)
    s = _AR_OVERLAP_STREAMS.get(dev_idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _AR_OVERLAP_STREAMS[dev_idx] = s
    entry = _AR_OVERLAP_EVENTS.get(dev_idx)
    if entry is None or len(entry[1]) < num_chunks:
        ev_start = entry[0] if entry is not None else torch.cuda.Event()
        ev_done = entry[2] if entry is not None else torch.cuda.Event()
        ev_list = list(entry[1]) if entry is not None else []
        while len(ev_list) < num_chunks:
            ev_list.append(torch.cuda.Event())
        entry = (ev_start, ev_list, ev_done)
        _AR_OVERLAP_EVENTS[dev_idx] = entry
    return s, entry[0], entry[1], entry[2]


def _compute_row_chunks(
    total_rows: int,
    num_chunks: int,
    align_rows: int = 16,
) -> list[tuple[int, int]]:
    m = int(total_rows)
    if m <= 0:
        return []
    nc = max(1, min(int(num_chunks), m))
    if nc == 1:
        return [(0, m)]
    base = ((m + nc - 1) // nc)
    if align_rows > 1 and m >= align_rows * 2:
        base = max(align_rows, ((base + align_rows - 1) // align_rows) * align_rows)
    chunks: list[tuple[int, int]] = []
    r0 = 0
    while r0 < m:
        r1 = min(m, r0 + base)
        chunks.append((r0, r1))
        r0 = r1
    return chunks


def p2p_allreduce_then_apply_overlap(
    ring: SymmSlotRing,
    inp: torch.Tensor,
    ar_out: torch.Tensor,
    apply_chunk_fn: Callable[[int, int, torch.Tensor], Any],
    *,
    chunks: Sequence[tuple[int, int]] | None = None,
    num_chunks: int = 4,
    align_rows: int = 16,
    residual: torch.Tensor | None = None,
    n_ctas_override: int | None = None,
    first_ring: SymmSlotRing | None = None,
    first_n_ctas: int | None = None,
) -> None:
    """Overlap chunked 0-ULP ``p2p_allreduce_into`` on a comm stream with per-chunk downstream compute.

    ``chunks`` must be collective-invariant across all ranks. When ``num_chunks == 1`` or
    stream capture is active, runs serially. All ``comm_stream`` work joins ``main_stream``
    before returning so caller buffers remain lifetime-safe without ``record_stream`` bloat.
    Optional ``first_ring``/``first_n_ctas`` runs chunk 0 solo at full GPU width while
    later overlapped chunks use ``ring``/``n_ctas_override`` to avoid starving compute.
    """
    m = int(inp.shape[0])
    if m == 0:
        return
    with torch.cuda.device(inp.device):
        _p2p_allreduce_then_apply_overlap_body(
            ring, inp, ar_out, apply_chunk_fn, m,
            chunks=chunks, num_chunks=num_chunks, align_rows=align_rows,
            residual=residual, n_ctas_override=n_ctas_override,
            first_ring=first_ring, first_n_ctas=first_n_ctas,
        )


def _p2p_allreduce_then_apply_overlap_body(
    ring: SymmSlotRing,
    inp: torch.Tensor,
    ar_out: torch.Tensor,
    apply_chunk_fn: Callable[[int, int, torch.Tensor], Any],
    m: int,
    *,
    chunks: Sequence[tuple[int, int]] | None = None,
    num_chunks: int = 4,
    align_rows: int = 16,
    residual: torch.Tensor | None = None,
    n_ctas_override: int | None = None,
    first_ring: SymmSlotRing | None = None,
    first_n_ctas: int | None = None,
) -> None:
    h = int(inp.numel() // m)
    plan = list(chunks) if chunks is not None else _compute_row_chunks(m, num_chunks, align_rows)

    def _run_ar_c(rg: SymmSlotRing, i_c: torch.Tensor, o_c: torch.Tensor, r_c: torch.Tensor | None, ne: int, ctas: int | None) -> None:
        if rg.num_slots == 2 and rg._sig_bytes >= SYMM_P3_2SLOT_SIG_BYTES:
            p2p_allreduce_2slot_1tile_into(rg, i_c, o_c, ne, residual=r_c, n_ctas=ctas)
        else:
            p2p_allreduce_into(rg, i_c, o_c, ne, is_capturing=False, residual=r_c, n_ctas_override=ctas)

    is_cross_host = bool(getattr(ring.pool, "is_cross_host", False))
    if len(plan) <= 1 or torch.cuda.is_current_stream_capturing() or is_cross_host:
        rg0 = (
            ring
            if (is_cross_host and ring.num_slots >= 3)
            else (first_ring if first_ring is not None else ring)
        )
        c0 = (
            _sm100_ar_ctas_for_device(inp.device, is_cross_host=True)
            if is_cross_host
            else (first_n_ctas if first_n_ctas is not None else n_ctas_override)
        )
        _run_ar_c(rg0, inp.view(-1), ar_out.view(-1), (None if residual is None else residual.view(-1)), m * h, c0)
        apply_chunk_fn(0, m, ar_out)
        return

    main_stream = torch.cuda.current_stream(inp.device)
    comm_stream, ev_start, ev_ar, ev_done = _get_ar_overlap_ctx(inp.device, len(plan))
    ev_start.record(main_stream)
    comm_stream.wait_event(ev_start)

    for i, (r0, r1) in enumerate(plan):
        with torch.cuda.stream(comm_stream):
            res_c = None if residual is None else residual[r0:r1].view(-1)
            rg_i = (first_ring if (i == 0 and first_ring is not None) else ring)
            c_i = (first_n_ctas if (i == 0 and first_n_ctas is not None) else n_ctas_override)
            _run_ar_c(rg_i, inp[r0:r1].view(-1), ar_out[r0:r1].view(-1), res_c, (r1 - r0) * h, c_i)
            ev_ar[i].record(comm_stream)
        if i > 0:
            pr0, pr1 = plan[i - 1]
            main_stream.wait_event(ev_ar[i - 1])
            apply_chunk_fn(pr0, pr1, ar_out[pr0:pr1])

    last_r0, last_r1 = plan[-1]
    ev_done.record(comm_stream)
    main_stream.wait_event(ev_ar[len(plan) - 1])
    apply_chunk_fn(last_r0, last_r1, ar_out[last_r0:last_r1])
    main_stream.wait_event(ev_done)


def apply_then_p2p_allreduce_overlap(
    ring: SymmSlotRing,
    ar_out: torch.Tensor,
    produce_chunk_fn: Callable[[int, int, torch.Tensor], Any],
    *,
    chunks: Sequence[tuple[int, int]] | None = None,
    num_chunks: int = 4,
    align_rows: int = 16,
    residual: torch.Tensor | None = None,
    n_ctas_override: int | None = None,
    last_ring: SymmSlotRing | None = None,
    last_n_ctas: int | None = None,
) -> None:
    """Overlap chunked local producer compute on ``main_stream`` with 0-ULP ``p2p_allreduce_into``."""
    m = int(ar_out.shape[0])
    if m == 0:
        return
    with torch.cuda.device(ar_out.device):
        _apply_then_p2p_allreduce_overlap_body(
            ring, ar_out, produce_chunk_fn, m,
            chunks=chunks, num_chunks=num_chunks, align_rows=align_rows,
            residual=residual, n_ctas_override=n_ctas_override,
            last_ring=last_ring, last_n_ctas=last_n_ctas,
        )


def _apply_then_p2p_allreduce_overlap_body(
    ring: SymmSlotRing,
    ar_out: torch.Tensor,
    produce_chunk_fn: Callable[[int, int, torch.Tensor], Any],
    m: int,
    *,
    chunks: Sequence[tuple[int, int]] | None = None,
    num_chunks: int = 4,
    align_rows: int = 16,
    residual: torch.Tensor | None = None,
    n_ctas_override: int | None = None,
    last_ring: SymmSlotRing | None = None,
    last_n_ctas: int | None = None,
) -> None:
    h = int(ar_out.numel() // m)
    plan = list(chunks) if chunks is not None else _compute_row_chunks(m, num_chunks, align_rows)

    def _run_ar(rg: SymmSlotRing, t_1d: torch.Tensor, res_1d: torch.Tensor | None, ne: int, ctas: int | None) -> None:
        if rg.num_slots == 2 and rg._sig_bytes >= SYMM_P3_2SLOT_SIG_BYTES:
            p2p_allreduce_2slot_1tile_into(rg, t_1d, t_1d, ne, residual=res_1d, n_ctas=ctas)
        else:
            p2p_allreduce_into(
                rg, t_1d, t_1d, ne, is_capturing=False, residual=res_1d, n_ctas_override=ctas,
            )

    is_cross_host = bool(getattr(ring.pool, "is_cross_host", False))
    if len(plan) <= 1 or torch.cuda.is_current_stream_capturing() or is_cross_host:
        produce_chunk_fn(0, m, ar_out)
        rgl = ring if (is_cross_host and ring.num_slots >= 3) else (last_ring if last_ring is not None else ring)
        cl = (
            _sm100_ar_ctas_for_device(ar_out.device, is_cross_host=True)
            if is_cross_host
            else (last_n_ctas if last_n_ctas is not None else n_ctas_override)
        )
        _run_ar(rgl, ar_out.view(-1), (None if residual is None else residual.view(-1)), m * h, cl)
        return

    main_stream = torch.cuda.current_stream(ar_out.device)
    comm_stream, _ev_start, ev_prod, ev_done = _get_ar_overlap_ctx(ar_out.device, len(plan))
    r0_0, r1_0 = plan[0]
    produce_chunk_fn(r0_0, r1_0, ar_out[r0_0:r1_0])
    ev_prod[0].record(main_stream)

    for i in range(1, len(plan)):
        pr0, pr1 = plan[i - 1]
        r0, r1 = plan[i]
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_prod[i - 1])
            res_p = None if residual is None else residual[pr0:pr1].view(-1)
            _run_ar(ring, ar_out[pr0:pr1].view(-1), res_p, (pr1 - pr0) * h, n_ctas_override)
        produce_chunk_fn(r0, r1, ar_out[r0:r1])
        ev_prod[i].record(main_stream)

    lr0, lr1 = plan[-1]
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ev_prod[len(plan) - 1])
        res_l = None if residual is None else residual[lr0:lr1].view(-1)
        rgl = last_ring if last_ring is not None else ring
        cl = last_n_ctas if last_n_ctas is not None else n_ctas_override
        _run_ar(rgl, ar_out[lr0:lr1].view(-1), res_l, (lr1 - lr0) * h, cl)
        ev_done.record(comm_stream)
    main_stream.wait_event(ev_done)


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


# ---------------------------------------------------------------------------
# Blackwell SHARP v4 / NVSwitch Multicast AllReduce (backward_tol ONLY!)
# ---------------------------------------------------------------------------


class _CUmulticastObjectProp(ctypes.Structure):
    _fields_ = [
        ("numDevices", ctypes.c_uint32),
        ("size", ctypes.c_size_t),
        ("handleTypes", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
    ]


_SHARP_V4_PTX_CACHE: dict[tuple[str, int], tuple[Any, Any]] = {}
_SHARP_V4_LOCK = threading.Lock()
_SHARP_V4_DEFAULT_SLOT_BYTES: int = 64 * 1024 * 1024  # 64 MiB/slot * 4 + 2 MiB bar page = 258 MiB


def _build_sharp_v4_ptx(arch: str, ptx_ver: str) -> str:
    """Single-kernel ping-pong SHARP v4 AllReduce (backward_tol ONLY, explicit .acc::f32).

    Uses ``multimem.red.release.sys.global.add.u32`` single-instruction hardware barriers,
    2-stage software-pipelined full-duplex ``multimem.ld_reduce || multimem.st``,
    and streaming ``.cs`` HBM3e staging copies.
    """
    return f"""
.version {ptx_ver}
.target {arch}
.address_size 64

.visible .entry sharp_v4_bwd_ar_kernel(
    .param .u64 src_ptr,
    .param .u64 dst_ptr,
    .param .u64 loc_in_ptr,
    .param .u64 loc_out_ptr,
    .param .u64 mc_in_ptr,
    .param .u64 mc_out_ptr,
    .param .u64 n_vec4,
    .param .u32 rank,
    .param .u32 ws,
    .param .u64 mc_bar_ptr,
    .param .u64 loc_bar_ptr,
    .param .u64 local_state_ptr,
    .param .u32 epoch
) {{
    .reg .u64 %rd<28>;
    .reg .u32 %r<20>;
    .reg .pred %p<8>;
    .reg .b32 %a0,%a1,%a2,%a3,%b0,%b1,%b2,%b3,%c0,%c1,%c2,%c3,%d0,%d1,%d2,%d3;
    .reg .b32 %e0,%e1,%e2,%e3,%f0,%f1,%f2,%f3,%g0,%g1,%g2,%g3,%h0,%h1,%h2,%h3;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %nctaid.x;
    ld.param.u64 %rd0, [src_ptr];
    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [loc_in_ptr];
    ld.param.u64 %rd3, [loc_out_ptr];
    ld.param.u64 %rd4, [mc_in_ptr];
    ld.param.u64 %rd5, [mc_out_ptr];
    ld.param.u64 %rd6, [n_vec4];
    ld.param.u32 %r4, [rank];
    ld.param.u32 %r5, [ws];
    ld.param.u64 %rd22, [mc_bar_ptr];
    ld.param.u64 %rd23, [loc_bar_ptr];
    ld.param.u64 %rd8, [local_state_ptr];
    ld.param.u32 %r6, [epoch];

    // Phase 1: Streaming copy src -> local unicast mc_in[slot] (16B vectorized, 4x ILP).
    mad.lo.u32 %r7, %r0, %r1, %r2;
    cvt.u64.u32 %rd9, %r7;
    mul.lo.u32 %r8, %r3, %r1;
    cvt.u64.u32 %rd10, %r8;
    shl.b64 %rd11, %rd10, 2;
    shl.b64 %rd12, %rd10, 1;
    add.u64 %rd13, %rd12, %rd10;
    shl.b64 %rd16, %rd10, 4;

    mov.u64 %rd14, %rd9;
CI4:
    add.u64 %rd15, %rd14, %rd13;
    setp.ge.u64 %p0, %rd15, %rd6;
    @%p0 bra CI_TAIL;
    shl.b64 %rd15, %rd14, 4;
    add.u64 %rd17, %rd0, %rd15;
    add.u64 %rd18, %rd2, %rd15;
    ld.global.cs.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd17];
    add.u64 %rd19, %rd17, %rd16;
    ld.global.cs.v4.b32 {{%b0,%b1,%b2,%b3}}, [%rd19];
    add.u64 %rd19, %rd19, %rd16;
    ld.global.cs.v4.b32 {{%c0,%c1,%c2,%c3}}, [%rd19];
    add.u64 %rd19, %rd19, %rd16;
    ld.global.cs.v4.b32 {{%d0,%d1,%d2,%d3}}, [%rd19];
    st.global.cs.v4.b32 [%rd18], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd19, %rd18, %rd16;
    st.global.cs.v4.b32 [%rd19], {{%b0,%b1,%b2,%b3}};
    add.u64 %rd19, %rd19, %rd16;
    st.global.cs.v4.b32 [%rd19], {{%c0,%c1,%c2,%c3}};
    add.u64 %rd19, %rd19, %rd16;
    st.global.cs.v4.b32 [%rd19], {{%d0,%d1,%d2,%d3}};
    add.u64 %rd14, %rd14, %rd11;
    bra CI4;
CI_TAIL:
    setp.ge.u64 %p0, %rd14, %rd6;
    @%p0 bra BAR1;
    shl.b64 %rd15, %rd14, 4;
    add.u64 %rd17, %rd0, %rd15;
    add.u64 %rd18, %rd2, %rd15;
    ld.global.cs.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd17];
    st.global.cs.v4.b32 [%rd18], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd14, %rd14, %rd10;
    bra CI_TAIL;

    // Phase 2: Single-instruction multimem.red arrival barrier (only last CTA touches NVSwitch).
BAR1:
    bar.sync 0;
    setp.ne.u32 %p0, %r2, 0;
    @%p0 bra BAR1_SYNC;
    membar.gl;
    atom.global.acq_rel.gpu.add.u32 %r9, [%rd8], 1;
    add.u32 %r10, %r9, 1;
    setp.ne.u32 %p1, %r10, %r3;
    @%p1 bra BAR1_WAIT_LOCAL;
    st.global.u32 [%rd8], 0;
    membar.sys;
    mul.lo.u32 %r14, %r6, %r5;
    multimem.red.release.sys.global.add.u32 [%rd22], 1;
B1_SPIN:
    ld.relaxed.sys.global.u32 %r12, [%rd23];
    sub.u32 %r13, %r12, %r14;
    setp.lt.s32 %p4, %r13, 0;
    @%p4 bra B1_SPIN;
    ld.acquire.sys.global.u32 %r12, [%rd23];
    st.release.gpu.global.u32 [%rd8 + 4], %r6;
    bra BAR1_SYNC;
BAR1_WAIT_LOCAL:
    ld.acquire.gpu.global.u32 %r12, [%rd8 + 4];
    sub.u32 %r13, %r12, %r6;
    setp.lt.s32 %p4, %r13, 0;
    @%p4 bra BAR1_WAIT_LOCAL;
BAR1_SYNC:
    bar.sync 0;

    // Phase 3: 2-stage software-pipelined full-duplex sharded 1/W ld_reduce || st (.acc::f32).
    cvt.u64.u32 %rd17, %r5;
    div.u64 %rd18, %rd6, %rd17;
    add.u64 %rd18, %rd18, 1;
    cvt.u64.u32 %rd19, %r4;
    mul.lo.u64 %rd20, %rd19, %rd18;
    add.u64 %rd21, %rd20, %rd18;
    min.u64 %rd21, %rd21, %rd6;

    add.u64 %rd14, %rd20, %rd9;
    add.u64 %rd15, %rd14, %rd13;
    setp.ge.u64 %p0, %rd15, %rd21;
    @%p0 bra STAIL;
    shl.b64 %rd24, %rd14, 4;
    add.u64 %rd17, %rd4, %rd24;
    add.u64 %rd18, %rd5, %rd24;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%a0,%a1,%a2,%a3}}, [%rd17];
    add.u64 %rd19, %rd17, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%b0,%b1,%b2,%b3}}, [%rd19];
    add.u64 %rd19, %rd19, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%c0,%c1,%c2,%c3}}, [%rd19];
    add.u64 %rd19, %rd19, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%d0,%d1,%d2,%d3}}, [%rd19];
    add.u64 %rd14, %rd14, %rd11;
    shl.b64 %rd25, %rd11, 4;
PIPE_LOOP:
    add.u64 %rd15, %rd14, %rd13;
    setp.ge.u64 %p0, %rd15, %rd21;
    @%p0 bra PIPE_EPI;
    add.u64 %rd17, %rd17, %rd25;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%e0,%e1,%e2,%e3}}, [%rd17];
    multimem.st.relaxed.sys.global.v4.f32 [%rd18], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd19, %rd17, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%f0,%f1,%f2,%f3}}, [%rd19];
    add.u64 %rd24, %rd18, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%b0,%b1,%b2,%b3}};
    add.u64 %rd19, %rd19, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%g0,%g1,%g2,%g3}}, [%rd19];
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%c0,%c1,%c2,%c3}};
    add.u64 %rd19, %rd19, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%h0,%h1,%h2,%h3}}, [%rd19];
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%d0,%d1,%d2,%d3}};
    add.u64 %rd18, %rd18, %rd25;
    add.u64 %rd14, %rd14, %rd11;

    add.u64 %rd15, %rd14, %rd13;
    setp.ge.u64 %p0, %rd15, %rd21;
    @%p0 bra PIPE_EPI_E;
    add.u64 %rd17, %rd17, %rd25;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%a0,%a1,%a2,%a3}}, [%rd17];
    multimem.st.relaxed.sys.global.v4.f32 [%rd18], {{%e0,%e1,%e2,%e3}};
    add.u64 %rd19, %rd17, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%b0,%b1,%b2,%b3}}, [%rd19];
    add.u64 %rd24, %rd18, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%f0,%f1,%f2,%f3}};
    add.u64 %rd19, %rd19, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%c0,%c1,%c2,%c3}}, [%rd19];
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%g0,%g1,%g2,%g3}};
    add.u64 %rd19, %rd19, %rd16;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%d0,%d1,%d2,%d3}}, [%rd19];
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%h0,%h1,%h2,%h3}};
    add.u64 %rd18, %rd18, %rd25;
    add.u64 %rd14, %rd14, %rd11;
    bra PIPE_LOOP;
PIPE_EPI:
    multimem.st.relaxed.sys.global.v4.f32 [%rd18], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd24, %rd18, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%b0,%b1,%b2,%b3}};
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%c0,%c1,%c2,%c3}};
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%d0,%d1,%d2,%d3}};
    bra STAIL;
PIPE_EPI_E:
    multimem.st.relaxed.sys.global.v4.f32 [%rd18], {{%e0,%e1,%e2,%e3}};
    add.u64 %rd24, %rd18, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%f0,%f1,%f2,%f3}};
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%g0,%g1,%g2,%g3}};
    add.u64 %rd24, %rd24, %rd16;
    multimem.st.relaxed.sys.global.v4.f32 [%rd24], {{%h0,%h1,%h2,%h3}};
STAIL:
    setp.ge.u64 %p0, %rd14, %rd21;
    @%p0 bra BAR2;
    shl.b64 %rd15, %rd14, 4;
    add.u64 %rd17, %rd4, %rd15;
    add.u64 %rd18, %rd5, %rd15;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%a0,%a1,%a2,%a3}}, [%rd17];
    multimem.st.relaxed.sys.global.v4.f32 [%rd18], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd14, %rd14, %rd10;
    bra STAIL;

    // Phase 4: Single-instruction multimem.red exit barrier (cache-line offset +64).
BAR2:
    bar.sync 0;
    setp.ne.u32 %p0, %r2, 0;
    @%p0 bra BAR2_SYNC;
    membar.sys;
    atom.global.acq_rel.gpu.add.u32 %r9, [%rd8 + 8], 1;
    add.u32 %r10, %r9, 1;
    setp.ne.u32 %p1, %r10, %r3;
    @%p1 bra BAR2_WAIT_LOCAL;
    st.global.u32 [%rd8 + 8], 0;
    mul.lo.u32 %r14, %r6, %r5;
    multimem.red.release.sys.global.add.u32 [%rd22 + 64], 1;
B2_SPIN:
    ld.relaxed.sys.global.u32 %r12, [%rd23 + 64];
    sub.u32 %r13, %r12, %r14;
    setp.lt.s32 %p4, %r13, 0;
    @%p4 bra B2_SPIN;
    ld.acquire.sys.global.u32 %r12, [%rd23 + 64];
    st.release.gpu.global.u32 [%rd8 + 12], %r6;
    bra BAR2_SYNC;
BAR2_WAIT_LOCAL:
    ld.acquire.gpu.global.u32 %r12, [%rd8 + 12];
    sub.u32 %r13, %r12, %r6;
    setp.lt.s32 %p4, %r13, 0;
    @%p4 bra BAR2_WAIT_LOCAL;
BAR2_SYNC:
    bar.sync 0;

    // Phase 5: Streaming copy local unicast mc_out[slot] -> dst (16B vectorized, 4x ILP).
    mov.u64 %rd14, %rd9;
CO4:
    add.u64 %rd15, %rd14, %rd13;
    setp.ge.u64 %p0, %rd15, %rd6;
    @%p0 bra CO_TAIL;
    shl.b64 %rd15, %rd14, 4;
    add.u64 %rd17, %rd3, %rd15;
    add.u64 %rd18, %rd1, %rd15;
    ld.global.cs.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd17];
    add.u64 %rd19, %rd17, %rd16;
    ld.global.cs.v4.b32 {{%b0,%b1,%b2,%b3}}, [%rd19];
    add.u64 %rd19, %rd19, %rd16;
    ld.global.cs.v4.b32 {{%c0,%c1,%c2,%c3}}, [%rd19];
    add.u64 %rd19, %rd19, %rd16;
    ld.global.cs.v4.b32 {{%d0,%d1,%d2,%d3}}, [%rd19];
    st.global.cs.v4.b32 [%rd18], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd19, %rd18, %rd16;
    st.global.cs.v4.b32 [%rd19], {{%b0,%b1,%b2,%b3}};
    add.u64 %rd19, %rd19, %rd16;
    st.global.cs.v4.b32 [%rd19], {{%c0,%c1,%c2,%c3}};
    add.u64 %rd19, %rd19, %rd16;
    st.global.cs.v4.b32 [%rd19], {{%d0,%d1,%d2,%d3}};
    add.u64 %rd14, %rd14, %rd11;
    bra CO4;
CO_TAIL:
    setp.ge.u64 %p0, %rd14, %rd6;
    @%p0 bra EXIT;
    shl.b64 %rd15, %rd14, 4;
    add.u64 %rd17, %rd3, %rd15;
    add.u64 %rd18, %rd1, %rd15;
    ld.global.cs.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd17];
    st.global.cs.v4.b32 [%rd18], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd14, %rd14, %rd10;
    bra CO_TAIL;
EXIT:
    ret;
}}
"""


def _get_sharp_v4_kernel(lib: Any, device: torch.device) -> Any:
    """Compile (via ptxas) and cache SHARP v4 cubin function for ``device``."""
    cap = torch.cuda.get_device_capability(device)
    dev_idx = _resolve_dev_idx(device)
    arch = f"sm_{cap[0]}{cap[1]}a"
    key = (arch, dev_idx)
    cached = _SHARP_V4_PTX_CACHE.get(key)
    if cached is not None:
        return cached[1]
    with _SHARP_V4_LOCK:
        cached = _SHARP_V4_PTX_CACHE.get(key)
        if cached is not None:
            return cached[1]
        import shutil
        import subprocess
        import tempfile

        ptxas_bin = shutil.which("ptxas")
        if ptxas_bin is None:
            cand = Path("/usr/local/cuda/bin/ptxas")
            ptxas_bin = str(cand) if cand.exists() else ""
        if not ptxas_bin:
            raise RuntimeError("ptxas not found for SHARP v4 compilation")
        ptx_ver = "8.7" if cap == (10, 0) else "9.0"
        ptx = _build_sharp_v4_ptx(arch, ptx_ver)
        with tempfile.TemporaryDirectory() as td:
            ptx_f = Path(td) / "sharp_v4.ptx"
            cubin_f = Path(td) / "sharp_v4.cubin"
            ptx_f.write_text(ptx, encoding="utf-8")
            proc = subprocess.run(
                [ptxas_bin, f"-arch={arch}", "-O3", "-o", str(cubin_f), str(ptx_f)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ptxas failed ({arch}, ptx={ptx_ver}): {proc.stderr}")
            cubin = cubin_f.read_bytes()
        with torch.cuda.device(device):
            mod = ctypes.c_void_p(0)
            rc_m = int(lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin)))
            if rc_m != 0:
                raise RuntimeError(f"cuModuleLoadData(sharp_v4) failed rc={rc_m}")
            fn = ctypes.c_void_p(0)
            rc_f = int(lib.cuModuleGetFunction(ctypes.byref(fn), mod, b"sharp_v4_bwd_ar_kernel"))
            if rc_f != 0:
                raise RuntimeError(f"cuModuleGetFunction(sharp_v4) failed rc={rc_f}")
        _SHARP_V4_PTX_CACHE[key] = (mod, fn)
        return fn


_SHARP_V5_PIPE_PTX_CACHE: dict[tuple[str, int], tuple[Any, Any]] = {}


def _build_sharp_v5_pipe_ptx(arch: str, ptx_ver: str) -> str:
    """Low-register ILP=1 persistent ping-pong SHARP v5 AllReduce (backward_tol ONLY).

    Splits SMs into n_sw=32 NVSwitch multicast workers (32 regs, 0 spill, 4 CTAs/SM) and
    n_cp=n_sms-32 HBM3e streaming copy workers using loc_wb staging (ch=20 MiB).
    Uses barrier cache lines +256/+320/+384/+448 so sharp_v4 and sharp_v5_pipe never collide.
    """
    return f"""
.version {ptx_ver}
.target {arch}
.address_size 64

.visible .entry sharp_v5_pipe_bwd_ar_kernel(
    .param .u64 src_ptr, .param .u64 dst_ptr,
    .param .u64 loc_base_ptr, .param .u64 mc_base_ptr,
    .param .u64 slot_bytes, .param .u64 total_vec4, .param .u64 chunk_vec4,
    .param .u32 n_chunks, .param .u32 n_sw, .param .u32 n_cp,
    .param .u32 rank, .param .u32 ws,
    .param .u64 mc_bar_ptr, .param .u64 loc_bar_ptr, .param .u64 local_state_ptr,
    .param .u32 ep0, .param .u32 ep1
) {{
    .reg .u64 %rd<42>;
    .reg .u32 %r<30>;
    .reg .pred %p<12>;
    .reg .b32 %a0,%a1,%a2,%a3,%b0,%b1,%b2,%b3,%c0,%c1,%c2,%c3,%d0,%d1,%d2,%d3;

    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;
    ld.param.u64 %rd0, [src_ptr]; ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [loc_base_ptr]; ld.param.u64 %rd3, [mc_base_ptr];
    ld.param.u64 %rd4, [slot_bytes]; ld.param.u64 %rd5, [total_vec4]; ld.param.u64 %rd6, [chunk_vec4];
    ld.param.u32 %r3, [n_chunks]; ld.param.u32 %r4, [n_sw]; ld.param.u32 %r5, [n_cp];
    ld.param.u32 %r6, [rank]; ld.param.u32 %r7, [ws];
    ld.param.u64 %rd7, [mc_bar_ptr]; ld.param.u64 %rd8, [loc_bar_ptr]; ld.param.u64 %rd9, [local_state_ptr];
    ld.param.u32 %r8, [ep0]; ld.param.u32 %r9, [ep1];

    setp.lt.u32 %p0, %r0, %r4;
    @!%p0 bra COPY_ROLE;

    mad.lo.u32 %r10, %r0, %r1, %r2; cvt.u64.u32 %rd10, %r10;
    mul.lo.u32 %r11, %r4, %r1; cvt.u64.u32 %rd11, %r11;
    mov.u32 %r12, 0;
SW_LOOP:
    setp.ge.u32 %p1, %r12, %r3; @%p1 bra DONE;
    and.b32 %r13, %r12, 1; shr.u32 %r14, %r12, 1;
    setp.ne.u32 %p9, %r13, 0; selp.u32 %r15, %r9, %r8, %p9;
    add.u32 %r15, %r15, %r14; mul.lo.u32 %r16, %r15, %r7;
    shl.b32 %r17, %r13, 7; cvt.u64.u32 %rd15, %r17;
    add.u32 %r18, %r8, %r9; add.u32 %r18, %r18, %r12;
    setp.ne.u32 %p2, %r0, 0; @%p2 bra SW_WAIT_LOCAL;
    setp.ne.u32 %p2, %r2, 0; @%p2 bra SW_WAIT_SYNC;
    add.u64 %rd16, %rd8, %rd15;
SW_IN_SPIN:
    ld.relaxed.sys.global.u32 %r19, [%rd16]; sub.u32 %r20, %r19, %r16;
    setp.lt.s32 %p3, %r20, 0; @%p3 bra SW_IN_SPIN;
    ld.acquire.sys.global.u32 %r19, [%rd16];
    st.release.gpu.global.u32 [%rd9 + 12], %r18; bra SW_WAIT_SYNC;
SW_WAIT_LOCAL:
    setp.ne.u32 %p2, %r2, 0; @%p2 bra SW_WAIT_SYNC;
SW_LOC_SPIN:
    ld.acquire.gpu.global.u32 %r19, [%rd9 + 12]; sub.u32 %r20, %r19, %r18;
    setp.lt.s32 %p3, %r20, 0; @%p3 bra SW_LOC_SPIN;
SW_WAIT_SYNC:
    bar.sync 0;
    cvt.u64.u32 %rd17, %r12; mul.lo.u64 %rd17, %rd17, %rd6;
    sub.u64 %rd18, %rd5, %rd17; min.u64 %rd18, %rd18, %rd6;
    cvt.u64.u32 %rd19, %r13; shl.b64 %rd20, %rd4, 1; mul.lo.u64 %rd19, %rd19, %rd20;
    add.u64 %rd21, %rd3, %rd19; add.u64 %rd22, %rd21, %rd4;
    cvt.u64.u32 %rd23, %r7; div.u64 %rd24, %rd18, %rd23; add.u64 %rd24, %rd24, 1;
    cvt.u64.u32 %rd25, %r6; mul.lo.u64 %rd26, %rd25, %rd24;
    add.u64 %rd27, %rd26, %rd24; min.u64 %rd27, %rd27, %rd18;
    add.u64 %rd28, %rd26, %rd10;
SW_L1:
    setp.ge.u64 %p4, %rd28, %rd27;
    @%p4 bra SW_SIG_OUT;
    shl.b64 %rd30, %rd28, 4;
    add.u64 %rd31, %rd21, %rd30;
    add.u64 %rd32, %rd22, %rd30;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {{%a0,%a1,%a2,%a3}}, [%rd31];
    multimem.st.relaxed.sys.global.v4.f32 [%rd32], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd28, %rd28, %rd11;
    bra SW_L1;
SW_SIG_OUT:
    bar.sync 0; setp.ne.u32 %p2, %r2, 0; @%p2 bra SW_NEXT;
    membar.sys;
    add.u64 %rd38, %rd9, 24; setp.eq.u32 %p8, %r13, 0; selp.u64 %rd38, %rd9, %rd38, %p8;
    atom.global.acq_rel.gpu.add.u32 %r21, [%rd38], 1; add.u32 %r22, %r21, 1;
    setp.ne.u32 %p5, %r22, %r4; @%p5 bra SW_NEXT;
    st.global.u32 [%rd38], 0;
    add.u64 %rd16, %rd7, %rd15; add.u64 %rd16, %rd16, 64;
    multimem.red.release.sys.global.add.u32 [%rd16], 1;
SW_NEXT:
    add.u32 %r12, %r12, 1; bra SW_LOOP;

COPY_ROLE:
    sub.u32 %r25, %r0, %r4;
    mad.lo.u32 %r10, %r25, %r1, %r2; cvt.u64.u32 %rd10, %r10;
    mul.lo.u32 %r11, %r5, %r1; cvt.u64.u32 %rd11, %r11;
    shl.b64 %rd12, %rd11, 2; mov.u64 %rd13, 3; mul.lo.u64 %rd13, %rd13, %rd11;
    shl.b64 %rd14, %rd11, 4;
    mov.u32 %r12, 0;
CP_LOOP:
    setp.ge.u32 %p1, %r12, %r3; @%p1 bra CP_DRAIN;
    setp.lt.u32 %p6, %r12, 2; @%p6 bra CP_DO_CI;
    sub.u32 %r26, %r12, 2; and.b32 %r13, %r26, 1; shr.u32 %r14, %r26, 1;
    setp.ne.u32 %p9, %r13, 0; selp.u32 %r15, %r9, %r8, %p9;
    add.u32 %r15, %r15, %r14; mul.lo.u32 %r16, %r15, %r7;
    shl.b32 %r17, %r13, 7; add.u32 %r17, %r17, 64; cvt.u64.u32 %rd15, %r17;
    add.u32 %r18, %r8, %r9; add.u32 %r18, %r18, %r26;
    setp.ne.u32 %p2, %r25, 0; @%p2 bra CP_CO_WAIT_LOC;
    setp.ne.u32 %p2, %r2, 0; @%p2 bra CP_CO_WAIT_SYNC;
    add.u64 %rd16, %rd8, %rd15;
CP_CO_GSPIN:
    ld.relaxed.sys.global.u32 %r19, [%rd16]; sub.u32 %r20, %r19, %r16;
    setp.lt.s32 %p3, %r20, 0; @%p3 bra CP_CO_GSPIN;
    ld.acquire.sys.global.u32 %r19, [%rd16]; st.release.gpu.global.u32 [%rd9 + 16], %r18; bra CP_CO_WAIT_SYNC;
CP_CO_WAIT_LOC:
    setp.ne.u32 %p2, %r2, 0; @%p2 bra CP_CO_WAIT_SYNC;
CP_CO_LSPIN:
    ld.acquire.gpu.global.u32 %r19, [%rd9 + 16]; sub.u32 %r20, %r19, %r18;
    setp.lt.s32 %p3, %r20, 0; @%p3 bra CP_CO_LSPIN;
CP_CO_WAIT_SYNC:
    bar.sync 0;
    cvt.u64.u32 %rd17, %r26; mul.lo.u64 %rd17, %rd17, %rd6;
    sub.u64 %rd18, %rd5, %rd17; min.u64 %rd18, %rd18, %rd6;
    shl.b64 %rd30, %rd17, 4; add.u64 %rd31, %rd1, %rd30;
    cvt.u64.u32 %rd19, %r13; shl.b64 %rd20, %rd4, 1; mul.lo.u64 %rd19, %rd19, %rd20;
    add.u64 %rd32, %rd2, %rd19; add.u64 %rd32, %rd32, %rd4;
    mov.u64 %rd28, %rd10;
CP_CO4:
    add.u64 %rd29, %rd28, %rd13; setp.ge.u64 %p4, %rd29, %rd18; @%p4 bra CP_CO_TAIL;
    shl.b64 %rd33, %rd28, 4; add.u64 %rd34, %rd32, %rd33; add.u64 %rd35, %rd31, %rd33;
    ld.global.ca.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.ca.v4.b32 {{%b0,%b1,%b2,%b3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.ca.v4.b32 {{%c0,%c1,%c2,%c3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.ca.v4.b32 {{%d0,%d1,%d2,%d3}}, [%rd34];
    st.global.cs.v4.b32 [%rd35], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd35, %rd35, %rd14; st.global.cs.v4.b32 [%rd35], {{%b0,%b1,%b2,%b3}};
    add.u64 %rd35, %rd35, %rd14; st.global.cs.v4.b32 [%rd35], {{%c0,%c1,%c2,%c3}};
    add.u64 %rd35, %rd35, %rd14; st.global.cs.v4.b32 [%rd35], {{%d0,%d1,%d2,%d3}};
    add.u64 %rd28, %rd28, %rd12; bra CP_CO4;
CP_CO_TAIL:
    setp.ge.u64 %p4, %rd28, %rd18; @%p4 bra CP_DO_CI;
    shl.b64 %rd33, %rd28, 4; add.u64 %rd34, %rd32, %rd33; add.u64 %rd35, %rd31, %rd33;
    ld.global.ca.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd34]; st.global.cs.v4.b32 [%rd35], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd28, %rd28, %rd11; bra CP_CO_TAIL;
CP_DO_CI:
    and.b32 %r13, %r12, 1;
    cvt.u64.u32 %rd17, %r12; mul.lo.u64 %rd17, %rd17, %rd6;
    sub.u64 %rd18, %rd5, %rd17; min.u64 %rd18, %rd18, %rd6;
    shl.b64 %rd30, %rd17, 4; add.u64 %rd31, %rd0, %rd30;
    cvt.u64.u32 %rd19, %r13; shl.b64 %rd20, %rd4, 1; mul.lo.u64 %rd19, %rd19, %rd20;
    add.u64 %rd32, %rd2, %rd19;
    mov.u64 %rd28, %rd10;
CP_CI4:
    add.u64 %rd29, %rd28, %rd13; setp.ge.u64 %p4, %rd29, %rd18; @%p4 bra CP_CI_TAIL;
    shl.b64 %rd33, %rd28, 4; add.u64 %rd34, %rd31, %rd33; add.u64 %rd35, %rd32, %rd33;
    ld.global.cs.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.cs.v4.b32 {{%b0,%b1,%b2,%b3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.cs.v4.b32 {{%c0,%c1,%c2,%c3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.cs.v4.b32 {{%d0,%d1,%d2,%d3}}, [%rd34];
    st.global.wb.v4.b32 [%rd35], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd35, %rd35, %rd14; st.global.wb.v4.b32 [%rd35], {{%b0,%b1,%b2,%b3}};
    add.u64 %rd35, %rd35, %rd14; st.global.wb.v4.b32 [%rd35], {{%c0,%c1,%c2,%c3}};
    add.u64 %rd35, %rd35, %rd14; st.global.wb.v4.b32 [%rd35], {{%d0,%d1,%d2,%d3}};
    add.u64 %rd28, %rd28, %rd12; bra CP_CI4;
CP_CI_TAIL:
    setp.ge.u64 %p4, %rd28, %rd18; @%p4 bra CP_SIG_IN;
    shl.b64 %rd33, %rd28, 4; add.u64 %rd34, %rd31, %rd33; add.u64 %rd35, %rd32, %rd33;
    ld.global.cs.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd34]; st.global.wb.v4.b32 [%rd35], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd28, %rd28, %rd11; bra CP_CI_TAIL;
CP_SIG_IN:
    bar.sync 0; setp.ne.u32 %p2, %r2, 0; @%p2 bra CP_NEXT;
    membar.sys;
    add.u64 %rd38, %rd9, 20; setp.eq.u32 %p8, %r13, 0; add.u64 %rd39, %rd9, 4; selp.u64 %rd38, %rd39, %rd38, %p8;
    atom.global.acq_rel.gpu.add.u32 %r21, [%rd38], 1; add.u32 %r22, %r21, 1;
    setp.ne.u32 %p5, %r22, %r5; @%p5 bra CP_NEXT;
    st.global.u32 [%rd38], 0;
    shl.b32 %r17, %r13, 7; cvt.u64.u32 %rd15, %r17; add.u64 %rd16, %rd7, %rd15;
    multimem.red.release.sys.global.add.u32 [%rd16], 1;
CP_NEXT:
    add.u32 %r12, %r12, 1; bra CP_LOOP;

CP_DRAIN:
    mov.u32 %r27, 0;
    setp.gt.u32 %p7, %r3, 2;
    @%p7 sub.u32 %r27, %r3, 2;
CP_DR_LOOP:
    setp.ge.u32 %p1, %r27, %r3; @%p1 bra DONE;
    and.b32 %r13, %r27, 1; shr.u32 %r14, %r27, 1;
    setp.ne.u32 %p9, %r13, 0; selp.u32 %r15, %r9, %r8, %p9;
    add.u32 %r15, %r15, %r14; mul.lo.u32 %r16, %r15, %r7;
    shl.b32 %r17, %r13, 7; add.u32 %r17, %r17, 64; cvt.u64.u32 %rd15, %r17;
    add.u32 %r18, %r8, %r9; add.u32 %r18, %r18, %r27;
    setp.ne.u32 %p2, %r25, 0; @%p2 bra DR_WAIT_LOC;
    setp.ne.u32 %p2, %r2, 0; @%p2 bra DR_WAIT_SYNC;
    add.u64 %rd16, %rd8, %rd15;
DR_GSPIN:
    ld.relaxed.sys.global.u32 %r19, [%rd16]; sub.u32 %r20, %r19, %r16;
    setp.lt.s32 %p3, %r20, 0; @%p3 bra DR_GSPIN;
    ld.acquire.sys.global.u32 %r19, [%rd16]; st.release.gpu.global.u32 [%rd9 + 16], %r18; bra DR_WAIT_SYNC;
DR_WAIT_LOC:
    setp.ne.u32 %p2, %r2, 0; @%p2 bra DR_WAIT_SYNC;
DR_LSPIN:
    ld.acquire.gpu.global.u32 %r19, [%rd9 + 16]; sub.u32 %r20, %r19, %r18;
    setp.lt.s32 %p3, %r20, 0; @%p3 bra DR_LSPIN;
DR_WAIT_SYNC:
    bar.sync 0;
    cvt.u64.u32 %rd17, %r27; mul.lo.u64 %rd17, %rd17, %rd6;
    sub.u64 %rd18, %rd5, %rd17; min.u64 %rd18, %rd18, %rd6;
    shl.b64 %rd30, %rd17, 4; add.u64 %rd31, %rd1, %rd30;
    cvt.u64.u32 %rd19, %r13; shl.b64 %rd20, %rd4, 1; mul.lo.u64 %rd19, %rd19, %rd20;
    add.u64 %rd32, %rd2, %rd19; add.u64 %rd32, %rd32, %rd4;
    mov.u64 %rd28, %rd10;
DR_CO4:
    add.u64 %rd29, %rd28, %rd13; setp.ge.u64 %p4, %rd29, %rd18; @%p4 bra DR_CO_TAIL;
    shl.b64 %rd33, %rd28, 4; add.u64 %rd34, %rd32, %rd33; add.u64 %rd35, %rd31, %rd33;
    ld.global.ca.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.ca.v4.b32 {{%b0,%b1,%b2,%b3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.ca.v4.b32 {{%c0,%c1,%c2,%c3}}, [%rd34];
    add.u64 %rd34, %rd34, %rd14; ld.global.ca.v4.b32 {{%d0,%d1,%d2,%d3}}, [%rd34];
    st.global.cs.v4.b32 [%rd35], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd35, %rd35, %rd14; st.global.cs.v4.b32 [%rd35], {{%b0,%b1,%b2,%b3}};
    add.u64 %rd35, %rd35, %rd14; st.global.cs.v4.b32 [%rd35], {{%c0,%c1,%c2,%c3}};
    add.u64 %rd35, %rd35, %rd14; st.global.cs.v4.b32 [%rd35], {{%d0,%d1,%d2,%d3}};
    add.u64 %rd28, %rd28, %rd12; bra DR_CO4;
DR_CO_TAIL:
    setp.ge.u64 %p4, %rd28, %rd18; @%p4 bra DR_NEXT;
    shl.b64 %rd33, %rd28, 4; add.u64 %rd34, %rd32, %rd33; add.u64 %rd35, %rd31, %rd33;
    ld.global.ca.v4.b32 {{%a0,%a1,%a2,%a3}}, [%rd34]; st.global.cs.v4.b32 [%rd35], {{%a0,%a1,%a2,%a3}};
    add.u64 %rd28, %rd28, %rd11; bra DR_CO_TAIL;
DR_NEXT:
    add.u32 %r27, %r27, 1; bra CP_DR_LOOP;
DONE:
    ret;
}}
"""


def _get_sharp_v5_pipe_kernel(lib: Any, device: torch.device) -> Any:
    """Compile (via ptxas) and cache SHARP v5 pipe cubin function for ``device``."""
    cap = torch.cuda.get_device_capability(device)
    dev_idx = _resolve_dev_idx(device)
    arch = f"sm_{cap[0]}{cap[1]}a"
    key = (arch, dev_idx)
    cached = _SHARP_V5_PIPE_PTX_CACHE.get(key)
    if cached is not None:
        return cached[1]
    with _SHARP_V4_LOCK:
        cached = _SHARP_V5_PIPE_PTX_CACHE.get(key)
        if cached is not None:
            return cached[1]
        import shutil
        import subprocess
        import tempfile

        ptxas_bin = shutil.which("ptxas")
        if ptxas_bin is None:
            cand = Path("/usr/local/cuda/bin/ptxas")
            ptxas_bin = str(cand) if cand.exists() else ""
        if not ptxas_bin:
            raise RuntimeError("ptxas not found for SHARP v5 compilation")
        ptx_ver = "8.7" if cap == (10, 0) else "9.0"
        ptx = _build_sharp_v5_pipe_ptx(arch, ptx_ver)
        with tempfile.TemporaryDirectory() as td:
            ptx_f = Path(td) / "sharp_v5_pipe.ptx"
            cubin_f = Path(td) / "sharp_v5_pipe.cubin"
            ptx_f.write_text(ptx, encoding="utf-8")
            proc = subprocess.run(
                [ptxas_bin, f"-arch={arch}", "-O3", "-o", str(cubin_f), str(ptx_f)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ptxas sharp_v5 failed ({arch}, ptx={ptx_ver}): {proc.stderr}")
            cubin = cubin_f.read_bytes()
        with torch.cuda.device(device):
            mod = ctypes.c_void_p(0)
            rc_m = int(lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin)))
            if rc_m != 0:
                raise RuntimeError(f"cuModuleLoadData(sharp_v5_pipe) failed rc={rc_m}")
            fn = ctypes.c_void_p(0)
            rc_f = int(lib.cuModuleGetFunction(ctypes.byref(fn), mod, b"sharp_v5_pipe_bwd_ar_kernel"))
            if rc_f != 0:
                raise RuntimeError(f"cuModuleGetFunction(sharp_v5_pipe) failed rc={rc_f}")
        _SHARP_V5_PIPE_PTX_CACHE[key] = (mod, fn)
        return fn


def _exchange_single_fd_star(
    store: Any,
    sess_key: str,
    rank: int,
    world_size: int,
    local_fd: int,
) -> int:
    """Broadcast rank 0's POSIX FD to ranks 1..world_size-1 via abstract Unix socket."""
    item_sz = array.array("i").itemsize
    if rank == 0:
        sock_token = secrets.token_hex(8)
        sock_name = f"\0invrl_mc_{os.getpid()}_{sock_token}"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.settimeout(_VMM_SOCK_TIMEOUT_S)
        conns: list[socket.socket] = []
        published = False
        try:
            srv.bind(sock_name)
            srv.listen(world_size)
            store.set(f"{sess_key}/mc_sock", f"{os.getpid()}_{sock_token}".encode("utf-8"))
            published = True
            for _ in range(world_size - 1):
                c, _ = srv.accept()
                c.settimeout(_VMM_SOCK_TIMEOUT_S)
                c.sendmsg(
                    [b"\x01"],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [int(local_fd)]))],
                )
                conns.append(c)
            for c in conns:
                c.recv(1)
            return int(local_fd)
        except Exception:
            if not published:
                try:
                    store.set(f"{sess_key}/mc_sock", b"")
                except Exception:
                    pass
            raise
        finally:
            for c in conns:
                try:
                    c.close()
                except OSError:
                    pass
            try:
                srv.close()
            except OSError:
                pass
    raw_tok = store.get(f"{sess_key}/mc_sock")
    tok = raw_tok.decode("utf-8") if isinstance(raw_tok, bytes) else str(raw_tok)
    if not tok:
        raise OSError("rank 0 multicast socket setup failed")
    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    cli.settimeout(_VMM_SOCK_TIMEOUT_S)
    try:
        cli.connect(f"\0invrl_mc_{tok}")
        _, anc, _, _ = cli.recvmsg(1, socket.CMSG_SPACE(item_sz))
        fds = array.array("i")
        for lvl, typ, data in anc:
            if lvl == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
                fds.frombytes(data[: len(data) - (len(data) % item_sz)])
        cli.sendall(b"\x01")
        if len(fds) != 1:
            raise OSError("missing multicast POSIX FD from rank 0")
        return int(fds[0])
    finally:
        cli.close()


class SymmMulticastPool:
    """Blackwell SHARP v4 NVSwitch Multicast pool (strictly for ``backward_tol``!).

    Supports both intra-node ``POSIX_FD`` (8xB200, 4xGB300) and cross-node
    NVL72 ``CU_MEM_HANDLE_TYPE_FABRIC`` (2x4 GB300). Allocates 4 contiguous
    ``slot_bytes`` regions (``in0, out0, in1, out1``) for ABA-free ping-pong.
    """

    _LOCK = threading.Lock()
    _CACHE: dict[tuple[str, int, str], "SymmMulticastPool | None"] = {}

    def __init__(
        self,
        *,
        libcuda: Any,
        device: torch.device,
        world_size: int,
        rank: int,
        slot_bytes: int,
        total_bytes: int,
        mc_hdl: int,
        phys_hdl: int,
        va_loc: int,
        va_mc: int,
        bar_offset: int,
        max_ctas: int,
        n_sms: int,
        fn_handle: Any,
        use_fabric: bool,
    ) -> None:
        self._lib = libcuda
        self.device = device
        self.dev_idx = _resolve_dev_idx(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.slot_bytes = int(slot_bytes)
        self.total_bytes = int(total_bytes)
        self._mc_hdl = int(mc_hdl)
        self._phys_hdl = int(phys_hdl)
        self.va_loc = int(va_loc)
        self.va_mc = int(va_mc)
        self.mc_bar_va = int(va_mc) + int(bar_offset)
        self.loc_bar_va = int(va_loc) + int(bar_offset)
        # Disjoint multicast barrier lines (+256/+320/+384/+448) so sharp_v4 and sharp_v5_pipe never collide.
        self.pipe_mc_bar_va = self.mc_bar_va + 256
        self.pipe_loc_bar_va = self.loc_bar_va + 256
        self.max_ctas = int(max_ctas)
        self.n_sms = int(n_sms)
        self.fn_handle = fn_handle
        self.fn_pipe_handle: Any = None
        self.use_fabric = bool(use_fabric)
        # Bytes [0..15] for sharp_v4; bytes [16..47] for sharp_v5_pipe (8 uint32 words).
        self.local_state = torch.zeros((16,), dtype=torch.uint32, device=device)
        self.epoch: int = 1
        self.pipe_ep: list[int] = [1, 1]
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with torch.cuda.device(self.device):
                for va in (self.va_loc, self.va_mc):
                    if va:
                        self._lib.cuMemUnmap(ctypes.c_uint64(va), ctypes.c_size_t(self.total_bytes))
                        self._lib.cuMemAddressFree(ctypes.c_uint64(va), ctypes.c_size_t(self.total_bytes))
                if self._phys_hdl:
                    self._lib.cuMemRelease(ctypes.c_uint64(self._phys_hdl))
                if self._mc_hdl:
                    self._lib.cuMemRelease(ctypes.c_uint64(self._mc_hdl))
        except Exception:
            pass

    @classmethod
    def get_or_create(
        cls,
        group: Any,
        device: torch.device,
        *,
        slot_bytes: int = _SHARP_V4_DEFAULT_SLOT_BYTES,
        tag: str = "bwd_sharp_v4",
    ) -> "SymmMulticastPool | None":
        if not dist.is_available() or not dist.is_initialized() or device.type != "cuda":
            return None
        if not is_sm100(device):
            return None
        pg = dist.group.WORLD if group is None else group
        group_name = getattr(pg, "group_name", None)
        if not isinstance(group_name, str) or not group_name:
            return None
        dev_idx = _resolve_dev_idx(device)
        key = (group_name, dev_idx, tag)
        with cls._LOCK:
            if key in cls._CACHE:
                return cls._CACHE[key]
            try:
                world_size = int(dist.get_world_size(pg))
                rank = int(dist.get_rank(pg))
            except Exception:
                cls._CACHE[key] = None
                return None
            if world_size not in (2, 4, 8):
                cls._CACHE[key] = None
                return None
            p2p_ok, is_cross_host = _classify_process_group_locality(pg, device, world_size)
            if not p2p_ok:
                cls._CACHE[key] = None
                return None
            c10d_mod = getattr(dist, "distributed_c10d", None)
            get_store = getattr(c10d_mod, "_get_process_group_store", None) if c10d_mod is not None else None
            store = get_store(pg) if callable(get_store) else None
            if store is None:
                cls._CACHE[key] = None
                return None

            lib = _get_libcuda()
            ht = _VMM_HANDLE_TYPE_FABRIC if is_cross_host else _VMM_HANDLE_TYPE_POSIX_FD
            local_ok = False
            mc_gran = 2 * 1024 * 1024
            aligned_slot = align_up(max(int(slot_bytes), mc_gran), mc_gran)
            bar_offset = 4 * aligned_slot
            total_bytes = bar_offset + mc_gran
            fn_handle = None
            max_ctas = 64
            n_sms = sm_count(device)
            try:
                with torch.cuda.device(device):
                    torch.cuda.current_stream(device)
                    mc_sup = ctypes.c_int(0)
                    # CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132
                    if int(lib.cuDeviceGetAttribute(ctypes.byref(mc_sup), 132, int(dev_idx))) == 0 and mc_sup.value == 1:
                        q_prop = _CUmulticastObjectProp(
                            numDevices=world_size, size=total_bytes, handleTypes=ht, flags=0
                        )
                        gran_c = ctypes.c_size_t(0)
                        if int(lib.cuMulticastGetGranularity(ctypes.byref(gran_c), ctypes.byref(q_prop), 0)) == 0 and gran_c.value > 0:
                            mc_gran = int(gran_c.value)
                            aligned_slot = align_up(max(int(slot_bytes), mc_gran), mc_gran)
                            bar_offset = 4 * aligned_slot
                            total_bytes = bar_offset + mc_gran
                            fn_handle = _get_sharp_v4_kernel(lib, device)
                            max_blk = ctypes.c_int(0)
                            if int(lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(max_blk), fn_handle, 512, 0)) == 0 and max_blk.value > 0:
                                max_ctas = int(max_blk.value) * n_sms
                            local_ok = True
            except Exception:
                local_ok = False

            if not _collective_all_ok(pg, device, local_ok):
                cls._CACHE[key] = None
                return None

            mc_hdl = ctypes.c_uint64(0)
            phys_hdl = ctypes.c_uint64(0)
            va_loc = ctypes.c_uint64(0)
            va_mc = ctypes.c_uint64(0)
            global_ranks = [int(dist.get_global_rank(pg, r)) for r in range(world_size)]
            sess_key = f"invrl_mc/{min(global_ranks)}/{group_name}/{tag}"

            def _cleanup_partial() -> None:
                try:
                    with torch.cuda.device(device):
                        for v in (va_loc.value, va_mc.value):
                            if v:
                                lib.cuMemUnmap(ctypes.c_uint64(v), ctypes.c_size_t(total_bytes))
                                lib.cuMemAddressFree(ctypes.c_uint64(v), ctypes.c_size_t(total_bytes))
                        if phys_hdl.value:
                            lib.cuMemRelease(phys_hdl)
                        if mc_hdl.value:
                            lib.cuMemRelease(mc_hdl)
                except Exception:
                    pass

            # Phase A: create/export/import multicast object + add every device (sentinel on rank0 failure).
            phase_a_ok = False
            published_key = False
            try:
                with torch.cuda.device(device):
                    mc_prop = _CUmulticastObjectProp(
                        numDevices=world_size, size=total_bytes, handleTypes=ht, flags=0
                    )
                    if is_cross_host:
                        if rank == 0:
                            if int(lib.cuMulticastCreate(ctypes.byref(mc_hdl), ctypes.byref(mc_prop))) != 0:
                                raise RuntimeError("cuMulticastCreate(fabric) failed")
                            fab = (ctypes.c_ubyte * _VMM_FABRIC_HANDLE_BYTES)()
                            if int(lib.cuMemExportToShareableHandle(ctypes.byref(fab), mc_hdl, ht, ctypes.c_uint64(0))) != 0:
                                raise RuntimeError("cuMemExportToShareableHandle(mc fabric) failed")
                            store.set(f"{sess_key}/mc_fab", bytes(fab).hex().encode("utf-8"))
                            published_key = True
                        else:
                            raw_f = store.get(f"{sess_key}/mc_fab")
                            hx = raw_f.decode("utf-8") if isinstance(raw_f, bytes) else str(raw_f)
                            if len(hx) != _VMM_FABRIC_HANDLE_BYTES * 2:
                                raise RuntimeError("rank 0 multicast fabric export failed")
                            pbuf = (ctypes.c_ubyte * _VMM_FABRIC_HANDLE_BYTES).from_buffer_copy(bytes.fromhex(hx))
                            if int(lib.cuMemImportFromShareableHandle(ctypes.byref(mc_hdl), ctypes.byref(pbuf), ht)) != 0:
                                raise RuntimeError("cuMemImportFromShareableHandle(mc fabric) failed")
                    else:
                        if rank == 0:
                            if int(lib.cuMulticastCreate(ctypes.byref(mc_hdl), ctypes.byref(mc_prop))) != 0:
                                raise RuntimeError("cuMulticastCreate(posix) failed")
                            mc_fd = ctypes.c_int(-1)
                            if int(lib.cuMemExportToShareableHandle(ctypes.byref(mc_fd), mc_hdl, ht, ctypes.c_uint64(0))) != 0:
                                raise RuntimeError("cuMemExportToShareableHandle(mc posix) failed")
                            published_key = True
                            try:
                                _exchange_single_fd_star(store, sess_key, rank, world_size, int(mc_fd.value))
                            finally:
                                os.close(mc_fd.value)
                        else:
                            rfd = _exchange_single_fd_star(store, sess_key, rank, world_size, -1)
                            try:
                                if int(lib.cuMemImportFromShareableHandle(ctypes.byref(mc_hdl), ctypes.c_void_p(rfd), ht)) != 0:
                                    raise RuntimeError("cuMemImportFromShareableHandle(mc posix) failed")
                            finally:
                                os.close(rfd)
                    if int(lib.cuMulticastAddDevice(mc_hdl, int(dev_idx))) != 0:
                        raise RuntimeError("cuMulticastAddDevice failed")
                phase_a_ok = True
            except Exception:
                if rank == 0 and not published_key:
                    try:
                        store.set(f"{sess_key}/{'mc_fab' if is_cross_host else 'mc_sock'}", b"")
                    except Exception:
                        pass
                phase_a_ok = False

            if not _collective_all_ok(pg, device, phase_a_ok):
                _cleanup_partial()
                cls._CACHE[key] = None
                return None

            # Phase B: allocate physical memory, bind to multicast object, map VAs, zero barrier pad.
            phase_b_ok = False
            try:
                with torch.cuda.device(device):
                    phys_prop = _CUmemAllocationProp(
                        type=_VMM_ALLOC_TYPE_PINNED,
                        requestedHandleTypes=ht,
                        location_type=_VMM_LOC_TYPE_DEVICE,
                        location_id=int(dev_idx),
                    )
                    if int(lib.cuMemCreate(ctypes.byref(phys_hdl), ctypes.c_size_t(total_bytes), ctypes.byref(phys_prop), ctypes.c_uint64(0))) != 0:
                        raise RuntimeError("cuMemCreate(mc phys) failed")
                    if int(lib.cuMulticastBindMem(mc_hdl, ctypes.c_size_t(0), phys_hdl, ctypes.c_size_t(0), ctypes.c_size_t(total_bytes), ctypes.c_uint64(0))) != 0:
                        raise RuntimeError("cuMulticastBindMem failed")
                    if int(lib.cuMemAddressReserve(ctypes.byref(va_loc), ctypes.c_size_t(total_bytes), ctypes.c_size_t(mc_gran), ctypes.c_uint64(0), ctypes.c_uint64(0))) != 0:
                        raise RuntimeError("cuMemAddressReserve(loc) failed")
                    if int(lib.cuMemMap(va_loc, ctypes.c_size_t(total_bytes), ctypes.c_size_t(0), phys_hdl, ctypes.c_uint64(0))) != 0:
                        raise RuntimeError("cuMemMap(loc) failed")
                    if int(lib.cuMemAddressReserve(ctypes.byref(va_mc), ctypes.c_size_t(total_bytes), ctypes.c_size_t(mc_gran), ctypes.c_uint64(0), ctypes.c_uint64(0))) != 0:
                        raise RuntimeError("cuMemAddressReserve(mc) failed")
                    if int(lib.cuMemMap(va_mc, ctypes.c_size_t(total_bytes), ctypes.c_size_t(0), mc_hdl, ctypes.c_uint64(0))) != 0:
                        raise RuntimeError("cuMemMap(mc) failed")
                    desc = _CUmemAccessDesc(
                        location_type=_VMM_LOC_TYPE_DEVICE,
                        location_id=int(dev_idx),
                        flags=_VMM_ACCESS_PROT_RW,
                    )
                    if int(lib.cuMemSetAccess(va_loc, ctypes.c_size_t(total_bytes), ctypes.byref(desc), ctypes.c_size_t(1))) != 0:
                        raise RuntimeError("cuMemSetAccess(loc) failed")
                    if int(lib.cuMemSetAccess(va_mc, ctypes.c_size_t(total_bytes), ctypes.byref(desc), ctypes.c_size_t(1))) != 0:
                        raise RuntimeError("cuMemSetAccess(mc) failed")
                stream_h = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
                if int(lib.cuMemsetD32Async(ctypes.c_uint64(va_loc.value + bar_offset), ctypes.c_uint32(0), ctypes.c_size_t(mc_gran // 4), stream_h)) != 0:
                    raise RuntimeError("cuMemsetD32Async(mc_bar) failed")
                torch.cuda.current_stream(device).synchronize()
                phase_b_ok = True
            except Exception:
                phase_b_ok = False

            if not _collective_all_ok(pg, device, phase_b_ok):
                _cleanup_partial()
                cls._CACHE[key] = None
                return None

            obj = cls(
                libcuda=lib,
                device=device,
                world_size=world_size,
                rank=rank,
                slot_bytes=aligned_slot,
                total_bytes=total_bytes,
                mc_hdl=int(mc_hdl.value),
                phys_hdl=int(phys_hdl.value),
                va_loc=int(va_loc.value),
                va_mc=int(va_mc.value),
                bar_offset=bar_offset,
                max_ctas=max_ctas,
                n_sms=n_sms,
                fn_handle=fn_handle,
                use_fabric=is_cross_host,
            )
            cls._CACHE[key] = obj
            return obj


def p2p_allreduce_bwd_sharp_into(
    mc_pool: SymmMulticastPool,
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    num_ctas: int | None = None,
) -> None:
    """Training-backward-only SHARP v4 NVSwitch AllReduce (explicit ``.acc::f32``).

    STRICTLY FORBIDDEN in forward 0-ULP paths. Uses ping-pong multicast slots,
    grid-level arrival/exit barriers (only last CTA signals peers), and 4x ILP
    sharded ``multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2`` +
    ``multimem.st.relaxed.sys.global.v4.f32``.
    """
    if mc_pool._closed:
        raise RuntimeError("p2p_allreduce_bwd_sharp_into called on a closed SymmMulticastPool")
    if src.dtype is not torch.bfloat16 or dst.dtype is not torch.bfloat16:
        raise ValueError("p2p_allreduce_bwd_sharp_into supports bfloat16 only")
    if src.device != mc_pool.device or dst.device != mc_pool.device:
        raise ValueError("p2p_allreduce_bwd_sharp_into requires src and dst on mc_pool.device")
    if not dst.is_contiguous():
        raise ValueError("p2p_allreduce_bwd_sharp_into requires contiguous dst")
    elem_count = int(src.numel())
    if elem_count == 0:
        return
    if (elem_count & 7) != 0 or (src.data_ptr() & 15) != 0 or (dst.data_ptr() & 15) != 0:
        raise ValueError("p2p_allreduce_bwd_sharp_into requires 16-byte aligned numel % 8 == 0")
    s_in = src if src.is_contiguous() else src.contiguous()
    if s_in.numel() != elem_count or dst.numel() < elem_count:
        raise ValueError("src/dst shape mismatch")
    total_bytes = elem_count * 2
    stream = ctypes.c_void_p(torch.cuda.current_stream(mc_pool.device).cuda_stream)
    slot_cap = mc_pool.slot_bytes
    if (
        num_ctas is None
        and total_bytes > 20 * 1024 * 1024
        and slot_cap >= 20 * 1024 * 1024
        and mc_pool.n_sms >= 64
        and mc_pool.world_size >= 4
    ):
        if mc_pool.fn_pipe_handle is None:
            mc_pool.fn_pipe_handle = _get_sharp_v5_pipe_kernel(mc_pool._lib, mc_pool.device)
        ch_bytes = 20 * 1024 * 1024
        n_ch = (total_bytes + ch_bytes - 1) // ch_bytes
        n_sw = 32
        n_cp = mc_pool.n_sms - n_sw
        e0, e1 = mc_pool.pipe_ep[0], mc_pool.pipe_ep[1]
        mc_pool.pipe_ep[0] = (e0 + ((n_ch + 1) // 2)) & 0xFFFFFFFF
        mc_pool.pipe_ep[1] = (e1 + (n_ch // 2)) & 0xFFFFFFFF
        src_p = ctypes.c_uint64(s_in.data_ptr())
        dst_p = ctypes.c_uint64(dst.data_ptr())
        lb_p = ctypes.c_uint64(mc_pool.va_loc)
        mb_p = ctypes.c_uint64(mc_pool.va_mc)
        sb_p = ctypes.c_uint64(slot_cap)
        tv4_p = ctypes.c_uint64(total_bytes // 16)
        cv4_p = ctypes.c_uint64(ch_bytes // 16)
        nch_p = ctypes.c_uint32(n_ch)
        nsw_p = ctypes.c_uint32(n_sw)
        ncp_p = ctypes.c_uint32(n_cp)
        r32_p = ctypes.c_uint32(mc_pool.rank)
        w32_p = ctypes.c_uint32(mc_pool.world_size)
        pmb_p = ctypes.c_uint64(mc_pool.pipe_mc_bar_va)
        plb_p = ctypes.c_uint64(mc_pool.pipe_loc_bar_va)
        pst_p = ctypes.c_uint64(mc_pool.local_state.data_ptr() + 16)
        e0_p = ctypes.c_uint32(e0)
        e1_p = ctypes.c_uint32(e1)
        args = (
            src_p, dst_p, lb_p, mb_p, sb_p, tv4_p, cv4_p,
            nch_p, nsw_p, ncp_p, r32_p, w32_p, pmb_p, plb_p, pst_p, e0_p, e1_p,
        )
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = int(
            mc_pool._lib.cuLaunchKernel(
                mc_pool.fn_pipe_handle,
                n_sw + n_cp,
                1,
                1,
                512,
                1,
                1,
                0,
                stream,
                ptrs,
                None,
            )
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(sharp_v5_pipe_bwd_ar_kernel) failed rc={rc}")
        return
    mc_bar_p = ctypes.c_uint64(mc_pool.mc_bar_va)
    loc_bar_p = ctypes.c_uint64(mc_pool.loc_bar_va)
    state_p = ctypes.c_uint64(mc_pool.local_state.data_ptr())
    r32 = ctypes.c_uint32(mc_pool.rank)
    w32 = ctypes.c_uint32(mc_pool.world_size)

    off_b = 0
    while off_b < total_bytes:
        chunk_b = min(total_bytes - off_b, slot_cap)
        ep = mc_pool.epoch
        mc_pool.epoch = (ep + 1) & 0xFFFFFFFF
        slot = ep & 1
        slot_off = slot * (2 * slot_cap)
        src_p = ctypes.c_uint64(s_in.data_ptr() + off_b)
        dst_p = ctypes.c_uint64(dst.data_ptr() + off_b)
        li_p = ctypes.c_uint64(mc_pool.va_loc + slot_off)
        lo_p = ctypes.c_uint64(mc_pool.va_loc + slot_off + slot_cap)
        mi_p = ctypes.c_uint64(mc_pool.va_mc + slot_off)
        mo_p = ctypes.c_uint64(mc_pool.va_mc + slot_off + slot_cap)
        n_vec4 = ctypes.c_uint64(chunk_b // 16)
        e32 = ctypes.c_uint32(ep)
        if num_ctas is not None:
            grid_x = min(int(num_ctas), mc_pool.max_ctas)
        elif chunk_b <= 2 * 1024 * 1024:
            grid_x = min(64, mc_pool.max_ctas)
        elif chunk_b <= 12 * 1024 * 1024:
            grid_x = min(96 if mc_pool.world_size >= 8 else mc_pool.n_sms, mc_pool.max_ctas)
        elif chunk_b <= 24 * 1024 * 1024:
            grid_x = min(128 if mc_pool.world_size >= 8 else 96, mc_pool.max_ctas)
        elif chunk_b <= 48 * 1024 * 1024:
            grid_x = min(96 if mc_pool.world_size >= 8 else 128, mc_pool.max_ctas)
        else:
            grid_x = min(128 if mc_pool.world_size >= 8 else mc_pool.n_sms, mc_pool.max_ctas)
        ps = (ctypes.c_void_p * 13)(
            ctypes.addressof(src_p),
            ctypes.addressof(dst_p),
            ctypes.addressof(li_p),
            ctypes.addressof(lo_p),
            ctypes.addressof(mi_p),
            ctypes.addressof(mo_p),
            ctypes.addressof(n_vec4),
            ctypes.addressof(r32),
            ctypes.addressof(w32),
            ctypes.addressof(mc_bar_p),
            ctypes.addressof(loc_bar_p),
            ctypes.addressof(state_p),
            ctypes.addressof(e32),
        )
        rc = int(
            mc_pool._lib.cuLaunchKernel(
                mc_pool.fn_handle,
                grid_x,
                1,
                1,
                512,
                1,
                1,
                0,
                stream,
                ps,
                None,
            )
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(sharp_v4_bwd_ar_kernel) failed rc={rc}")
        off_b += chunk_b


# ---------------------------------------------------------------------------
# 2-Slot Single-Tile RS+AG (<= 40 MiB, Zero Extra Barriers, Optional RMSNorm)
# ---------------------------------------------------------------------------

_P2P_2SLOT_RING_CACHE: dict[tuple[int, str], SymmSlotRing] = {}
_P2P_2SLOT_CACHE: dict[tuple[Any, ...], Callable[..., None]] = {}
_P2P_2SLOT_LOCK = threading.Lock()


def get_p2p_2slot_ring(
    group: Any,
    device: torch.device,
    world_size: int,
    slot_bytes_needed: int | None = None,
    *,
    tag: str = "p2p_2slot",
) -> SymmSlotRing | None:
    """Return a reusable 2-slot SymmSlotRing (up to ~20 MiB/slot, strictly <= 40 MiB total)."""
    max_slot = SYMM_P3_2SLOT_MAX_SLOT_BYTES
    if slot_bytes_needed is None:
        slot_bytes = max_slot
    else:
        slot_bytes = min(max_slot, align_up(max(int(slot_bytes_needed), SYMM_SLOT_ALIGN_BYTES), SYMM_SLOT_ALIGN_BYTES))
    total_bytes = 2 * slot_bytes + SYMM_P3_2SLOT_SIG_BYTES
    pool = SymmP2PPool.get_or_create(
        group,
        device,
        total_bytes,
        expected_world_size=world_size,
        tag=tag,
        max_bytes=DEFAULT_SYMM_MAX_BYTES,
    )
    if pool is None:
        return None
    ck = (id(pool), tag)
    with _P2P_2SLOT_LOCK:
        ring = _P2P_2SLOT_RING_CACHE.get(ck)
        if ring is None or ring.pool is not pool:
            ring = SymmSlotRing(
                pool,
                slot_bytes=slot_bytes,
                sig_bytes=SYMM_P3_2SLOT_SIG_BYTES,
                num_slots=2,
                max_bytes=DEFAULT_SYMM_MAX_BYTES,
                allow_2slot=True,
            )
            _P2P_2SLOT_RING_CACHE[ck] = ring
            return ring
        if ring.slot_bytes < slot_bytes or ring._generation != pool.generation:
            if not ring.ensure_layout(slot_bytes, sig_bytes=SYMM_P3_2SLOT_SIG_BYTES):
                return None
        return ring


def _compile_sm100_p2p_2slot_1tile_runner(
    world_size: int,
    rank: int,
    n_ctas: int = 128,
    num_threads: int = 512,
    *,
    has_residual: bool = False,
    has_rmsnorm: bool = False,
    zero_centered: bool = False,
) -> Callable[..., None]:
    """Compile 1-launch 2-slot single-tile RS+AG kernel with deferred s1_free release.

    Slot 0 carries RS peer slices; slot 1 carries AG peer slices. Exit uses one
    ``fence.acq_rel.gpu; atom.global.acq_rel.gpu.add.u32`` counter so the last CTA
    publishes ``s1_free = epoch`` to peers with zero extra barrier round-trip; the
    next call checks ``s1_free >= epoch - 1`` piggybacked inside ``sig1``.
    When ``has_rmsnorm=True``, Stage 2 processes complete rows per rank, fusing
    ``bf16(tree_reduce + residual)`` and FP32 RMSNorm before pushing normed rows.
    """
    if world_size not in (4, 8):
        raise ValueError(f"2-slot 1-tile RS+AG requires world_size in (4, 8), got {world_size}")
    if has_rmsnorm and num_threads != 512:
        raise ValueError("has_rmsnorm requires num_threads=512 (covers H <= 8192 at 2 vec8/thread)")

    def _build() -> Any:
        import cutlass
        import cutlass.cute as cute
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.compile_utils import make_fake_stream, make_fake_tensor as fake_tensor

        from .cute_ptx_math import (
            _pack_bf16x2,
            _rsqrt_rn,
            _shfl_bfly_f32,
            _unpack_bf16x2,
            bf16x2_add_rn as _bf16x2_add,
        )
        from .cute_ptx_mem import (
            ld_global_cg_u16 as _ld_cg_u16,
            ld_global_cg_u32 as _ld_cg_u32,
            ld_global_cg_v4_i32 as _ld_cg_v4_u32,
            ld_global_cs_v4_u32 as _ld_cs_v4_u32,
            ld_global_nc_u64 as _ld_u64,
            ld_global_nc_v4_u32 as _ld_nc_v4_u32,
            ld_global_u16 as _ld_u16,
            st_global_cg_u16 as _st_cg_u16,
            st_global_cg_u32 as _st_cg_u32,
            st_global_cg_v4_u32 as _st_cg_v4_u32,
            st_global_cs_v4_u32 as _st_cs_v4_u32,
            st_global_u16 as _st_u16,
            st_release_sys_global_u32 as _st_rel_sys_u32,
            wait_acquire_sys_global_u32 as _wait_acq_sys_u32,
        )

        @dsl_user_op
        def _atom_add_acq_rel_gpu_u32(addr_i64, val, *, loc=None, ip=None) -> cutlass.Uint32:
            return cutlass.Uint32(
                llvm.inline_asm(
                    cutlass.Uint32.mlir_type,
                    [
                        cutlass.Int64(addr_i64).ir_value(loc=loc, ip=ip),
                        cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
                    ],
                    "fence.acq_rel.gpu; atom.global.acq_rel.gpu.add.u32 $0, [$1], $2;",
                    "=r,l,r",
                    has_side_effects=True,
                    is_align_stack=False,
                    loc=loc,
                    ip=ip,
                )
            )

        def _reduce_v4_tree(ws_c, a, b, c, d, e, f, g, h):
            p01_0 = _bf16x2_add(a[0], b[0]); p01_1 = _bf16x2_add(a[1], b[1])
            p01_2 = _bf16x2_add(a[2], b[2]); p01_3 = _bf16x2_add(a[3], b[3])
            q03_0 = _bf16x2_add(p01_0, _bf16x2_add(c[0], d[0]))
            q03_1 = _bf16x2_add(p01_1, _bf16x2_add(c[1], d[1]))
            q03_2 = _bf16x2_add(p01_2, _bf16x2_add(c[2], d[2]))
            q03_3 = _bf16x2_add(p01_3, _bf16x2_add(c[3], d[3]))
            if cutlass.const_expr(ws_c == 4):
                return q03_0, q03_1, q03_2, q03_3
            q47_0 = _bf16x2_add(_bf16x2_add(e[0], f[0]), _bf16x2_add(g[0], h[0]))
            q47_1 = _bf16x2_add(_bf16x2_add(e[1], f[1]), _bf16x2_add(g[1], h[1]))
            q47_2 = _bf16x2_add(_bf16x2_add(e[2], f[2]), _bf16x2_add(g[2], h[2]))
            q47_3 = _bf16x2_add(_bf16x2_add(e[3], f[3]), _bf16x2_add(g[3], h[3]))
            return (
                _bf16x2_add(q03_0, q47_0),
                _bf16x2_add(q03_1, q47_1),
                _bf16x2_add(q03_2, q47_2),
                _bf16x2_add(q03_3, q47_3),
            )

        def _unpack_v4_to_f32_8(q0, q1, q2, q3):
            x0, x1 = _unpack_bf16x2(cutlass.Uint32(q0))
            x2, x3 = _unpack_bf16x2(cutlass.Uint32(q1))
            x4, x5 = _unpack_bf16x2(cutlass.Uint32(q2))
            x6, x7 = _unpack_bf16x2(cutlass.Uint32(q3))
            return x0, x1, x2, x3, x4, x5, x6, x7

        def _pack_f32_8_to_v4(x0, x1, x2, x3, x4, x5, x6, x7):
            return (
                _pack_bf16x2(x0, x1),
                _pack_bf16x2(x2, x3),
                _pack_bf16x2(x4, x5),
                _pack_bf16x2(x6, x7),
            )

        def _sum_sq_8(x0, x1, x2, x3, x4, x5, x6, x7):
            return (
                x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
            )

        def _apply_norm_8(x0, x1, x2, x3, x4, x5, x6, x7, w0, w1, w2, w3, rstd, zc):
            w00, w01 = _unpack_bf16x2(cutlass.Uint32(w0))
            w10, w11 = _unpack_bf16x2(cutlass.Uint32(w1))
            w20, w21 = _unpack_bf16x2(cutlass.Uint32(w2))
            w30, w31 = _unpack_bf16x2(cutlass.Uint32(w3))
            if cutlass.const_expr(zc):
                w00 = cutlass.Float32(1.0) + w00; w01 = cutlass.Float32(1.0) + w01
                w10 = cutlass.Float32(1.0) + w10; w11 = cutlass.Float32(1.0) + w11
                w20 = cutlass.Float32(1.0) + w20; w21 = cutlass.Float32(1.0) + w21
                w30 = cutlass.Float32(1.0) + w30; w31 = cutlass.Float32(1.0) + w31
            return (
                x0 * rstd * w00, x1 * rstd * w01,
                x2 * rstd * w10, x3 * rstd * w11,
                x4 * rstd * w20, x5 * rstd * w21,
                x6 * rstd * w30, x7 * rstd * w31,
            )

        def _store_v4_opt_res(out_ptr, res_ptr, boff, q0, q1, q2, q3, has_res_c):
            if cutlass.const_expr(has_res_c):
                r0, r1, r2, r3 = _ld_cs_v4_u32(res_ptr + boff)
                q0 = _bf16x2_add(q0, r0); q1 = _bf16x2_add(q1, r1)
                q2 = _bf16x2_add(q2, r2); q3 = _bf16x2_add(q3, r3)
            _st_cs_v4_u32(out_ptr + boff, q0, q1, q2, q3)

        class _Sm100P2p2Slot1TileKernel:
            def __init__(self):
                self.ws = world_size
                self.rk = rank
                self.ctas = n_ctas
                self.threads = num_threads
                self.ws_shift = 2 if world_size == 4 else 3
                self.has_res = has_residual
                self.has_norm = has_rmsnorm
                self.zc = zero_centered

            @cute.jit
            def __call__(self, mInp, mOut, mRes, mNormW, mMeta, mEpoch, n_rows, hidden, eps, stream):
                if cutlass.const_expr(self.has_norm):
                    @cute.struct
                    class SharedStorage:
                        red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 16], 16]
                    self.shared_storage = SharedStorage
                self.kernel(mInp, mOut, mRes, mNormW, mMeta, mEpoch, n_rows, hidden, eps).launch(
                    grid=(self.ctas, 1, 1),
                    block=(self.threads, 1, 1),
                    cluster=(2, 1, 1),
                    stream=stream,
                    use_pdl=True,
                )

            @cute.kernel
            def kernel(self, mInp, mOut, mRes, mNormW, mMeta, mEpoch, n_rows, hidden, eps):
                bidx, _, _ = cute.arch.block_idx()
                tidx, _, _ = cute.arch.thread_idx()
                pid = cutlass.Int64(bidx)
                tid = cutlass.Int64(tidx)

                inp_ptr = mInp.iterator.toint()
                out_ptr = mOut.iterator.toint()
                res_ptr = mRes.iterator.toint()
                nw_ptr = mNormW.iterator.toint()
                meta_ptr = mMeta.iterator.toint()
                epoch_ptr = mEpoch.iterator.toint()

                n_elems = cutlass.Int64(cute.size(mInp))
                n_vec = n_elems >> cutlass.Int64(3)
                tail_start = n_vec << cutlass.Int64(3)
                tail_count = n_elems - tail_start
                stride_vec = cutlass.Int64(self.ctas * self.threads)
                idx0 = pid * cutlass.Int64(self.threads) + tid
                ws64 = cutlass.Int64(self.ws)
                rk64 = cutlass.Int64(self.rk)
                ep_addr = epoch_ptr + pid * cutlass.Int64(4)

                # Slot 0 (RS) pointers [0..7], Slot 1 (AG) pointers [8..15], Signal pointers [16..23]
                p0 = _ld_u64(meta_ptr + cutlass.Int64(0))
                p1 = _ld_u64(meta_ptr + cutlass.Int64(8))
                p2 = _ld_u64(meta_ptr + cutlass.Int64(16))
                p3 = _ld_u64(meta_ptr + cutlass.Int64(24))
                p4 = _ld_u64(meta_ptr + cutlass.Int64(32)) if cutlass.const_expr(self.ws == 8) else p0
                p5 = _ld_u64(meta_ptr + cutlass.Int64(40)) if cutlass.const_expr(self.ws == 8) else p0
                p6 = _ld_u64(meta_ptr + cutlass.Int64(48)) if cutlass.const_expr(self.ws == 8) else p0
                p7 = _ld_u64(meta_ptr + cutlass.Int64(56)) if cutlass.const_expr(self.ws == 8) else p0

                a0 = _ld_u64(meta_ptr + cutlass.Int64(64))
                a1 = _ld_u64(meta_ptr + cutlass.Int64(72))
                a2 = _ld_u64(meta_ptr + cutlass.Int64(80))
                a3 = _ld_u64(meta_ptr + cutlass.Int64(88))
                a4 = _ld_u64(meta_ptr + cutlass.Int64(96)) if cutlass.const_expr(self.ws == 8) else a0
                a5 = _ld_u64(meta_ptr + cutlass.Int64(104)) if cutlass.const_expr(self.ws == 8) else a0
                a6 = _ld_u64(meta_ptr + cutlass.Int64(112)) if cutlass.const_expr(self.ws == 8) else a0
                a7 = _ld_u64(meta_ptr + cutlass.Int64(120)) if cutlass.const_expr(self.ws == 8) else a0

                my_rs = (
                    p0 if cutlass.const_expr(self.rk == 0) else (
                    p1 if cutlass.const_expr(self.rk == 1) else (
                    p2 if cutlass.const_expr(self.rk == 2) else (
                    p3 if cutlass.const_expr(self.rk == 3) else (
                    p4 if cutlass.const_expr(self.rk == 4) else (
                    p5 if cutlass.const_expr(self.rk == 5) else (
                    p6 if cutlass.const_expr(self.rk == 6) else p7))))))
                )
                my_ag = (
                    a0 if cutlass.const_expr(self.rk == 0) else (
                    a1 if cutlass.const_expr(self.rk == 1) else (
                    a2 if cutlass.const_expr(self.rk == 2) else (
                    a3 if cutlass.const_expr(self.rk == 3) else (
                    a4 if cutlass.const_expr(self.rk == 4) else (
                    a5 if cutlass.const_expr(self.rk == 5) else (
                    a6 if cutlass.const_expr(self.rk == 6) else a7))))))
                )
                my_sg = _ld_u64(meta_ptr + cutlass.Int64(128) + rk64 * cutlass.Int64(8))
                peer_sg = cutlass.Int64(0)
                peer_sig12_addr = cutlass.Int64(0)
                my_sig12_addr = cutlass.Int64(0)
                peer_free_addr = cutlass.Int64(0)
                my_free_addr = cutlass.Int64(0)
                if tidx < self.ws and tidx != self.rk:
                    peer_sg = _ld_u64(meta_ptr + cutlass.Int64(128) + tid * cutlass.Int64(8))
                    peer_sig12_addr = peer_sg + (pid * ws64 + rk64) * cutlass.Int64(4)
                    my_sig12_addr = my_sg + (pid * ws64 + tid) * cutlass.Int64(4)
                    # Per-CTA s1_free inside [8192:14336) (zero atomic contention!)
                    # Safe for both !has_norm (fixed_ag_slice_bytes + idx0) and has_norm
                    # (row-sharded r=bid across Stage 1, 2, 3 with fixed H per ring tag).
                    peer_free_addr = peer_sg + cutlass.Int64(6144) + (pid * ws64 + rk64) * cutlass.Int64(4)
                    my_free_addr = my_sg + cutlass.Int64(6144) + (pid * ws64 + tid) * cutlass.Int64(4)

                cute.arch.griddepcontrol_wait()
                slot_ep = _ld_cg_u32(ep_addr) + cutlass.Int32(1)
                sig1 = slot_ep * cutlass.Int32(2) - cutlass.Int32(1)
                sig2 = slot_ep * cutlass.Int32(2)
                prev_ep = slot_ep - cutlass.Int32(1)

                fixed_ag_slice_bytes = cutlass.Int64((SYMM_P3_2SLOT_MAX_SLOT_BYTES - 256) // (self.ws - 1) & ~255)
                slice_vecs = (
                    (((cutlass.Int64(n_rows) + cutlass.Int64(self.ws - 1)) >> cutlass.Int64(self.ws_shift)) * (cutlass.Int64(hidden) >> cutlass.Int64(3)))
                    if cutlass.const_expr(self.has_norm)
                    else ((n_vec + cutlass.Int64(self.ws - 1)) >> cutlass.Int64(self.ws_shift))
                )
                slice_bytes = ((slice_vecs + cutlass.Int64(15)) >> cutlass.Int64(4)) << cutlass.Int64(8)
                ag_slice_bytes = slice_bytes if cutlass.const_expr(self.has_norm) else fixed_ag_slice_bytes
                peers_m1 = cutlass.Int64(self.ws - 1)
                tail_off = peers_m1 * slice_bytes

                # Stage 1: Rotated-peer RS push into peers' slot 0.
                # When has_norm=True, partition strictly by row (r = bid, bid + n_ctas) so
                # per-CTA sig1/sig2/s1_free synchronize exact matching CTA ownership across all 3 stages.
                rs_ptrs = (p0, p1, p2, p3, p4, p5, p6, p7)
                ag_ptrs = (a0, a1, a2, a3, a4, a5, a6, a7)
                t_local = cutlass.Int32(0)
                if cutlass.const_expr(self.has_norm):
                    rows_per_rk_s1 = (cutlass.Int64(n_rows) + cutlass.Int64(self.ws - 1)) >> cutlass.Int64(self.ws_shift)
                    h_vec_s1 = cutlass.Int64(hidden) >> cutlass.Int64(3)
                    row_bytes_s1 = h_vec_s1 * cutlass.Int64(16)
                    tid1_s1 = tid + cutlass.Int64(512)
                    c0_s1 = tid < h_vec_s1
                    c1_s1 = tid1_s1 < h_vec_s1
                    for step in cutlass.range_constexpr(1, self.ws):
                        peer = (self.rk + step) % self.ws
                        peer_p = rs_ptrs[peer]
                        src_slot = self.rk if self.rk < peer else (self.rk - 1)
                        dst_base = peer_p + cutlass.Int64(src_slot) * slice_bytes
                        peer_row_off = cutlass.Int64(peer) * rows_per_rk_s1
                        r_s1 = pid
                        while r_s1 < rows_per_rk_s1:
                            if peer_row_off + r_s1 < cutlass.Int64(n_rows):
                                r_lo = r_s1 * h_vec_s1
                                r_gb = (peer_row_off + r_s1) * row_bytes_s1
                                if c0_s1:
                                    x0, x1, x2, x3 = _ld_cs_v4_u32(inp_ptr + r_gb + tid * cutlass.Int64(16))
                                    _st_cg_v4_u32(dst_base + (r_lo + tid) * cutlass.Int64(16), x0, x1, x2, x3)
                                if c1_s1:
                                    y0, y1, y2, y3 = _ld_cs_v4_u32(inp_ptr + r_gb + tid1_s1 * cutlass.Int64(16))
                                    _st_cg_v4_u32(dst_base + (r_lo + tid1_s1) * cutlass.Int64(16), y0, y1, y2, y3)
                            r_s1 = r_s1 + cutlass.Int64(self.ctas)
                else:
                    if bidx == 0 and tid < tail_count:
                        tboff = (tail_start + tid) * cutlass.Int64(2)
                        t_local = _ld_u16(inp_ptr + tboff)
                        t_slot = tail_off + rk64 * cutlass.Int64(16) + tid * cutlass.Int64(2)
                        for step in cutlass.range_constexpr(1, self.ws):
                            peer = (self.rk + step) % self.ws
                            _st_cg_u16(rs_ptrs[peer] + t_slot, t_local)

                    for step in cutlass.range_constexpr(1, self.ws):
                        peer = (self.rk + step) % self.ws
                        peer_p = rs_ptrs[peer]
                        src_slot = self.rk if self.rk < peer else (self.rk - 1)
                        dst_base = cutlass.Int64(src_slot) * slice_bytes
                        pg_base = cutlass.Int64(peer) * slice_vecs
                        idx = idx0
                        while idx + stride_vec < slice_vecs and pg_base + idx + stride_vec < n_vec:
                            g0 = pg_base + idx
                            g1 = g0 + stride_vec
                            x0, x1, x2, x3 = _ld_cs_v4_u32(inp_ptr + g0 * cutlass.Int64(16))
                            y0, y1, y2, y3 = _ld_cs_v4_u32(inp_ptr + g1 * cutlass.Int64(16))
                            _st_cg_v4_u32(peer_p + dst_base + idx * cutlass.Int64(16), x0, x1, x2, x3)
                            _st_cg_v4_u32(peer_p + dst_base + (idx + stride_vec) * cutlass.Int64(16), y0, y1, y2, y3)
                            idx = idx + stride_vec * cutlass.Int64(2)
                        while idx < slice_vecs:
                            g = pg_base + idx
                            if g < n_vec:
                                x0, x1, x2, x3 = _ld_cs_v4_u32(inp_ptr + g * cutlass.Int64(16))
                                _st_cg_v4_u32(peer_p + dst_base + idx * cutlass.Int64(16), x0, x1, x2, x3)
                            idx = idx + stride_vec

                # Barrier 1: RS complete AND peers released slot 1 (AG) from prev_ep.
                cute.arch.barrier()
                if tidx < self.ws and tidx != self.rk:
                    _st_rel_sys_u32(peer_sig12_addr, sig1)
                    _wait_acq_sys_u32(my_sig12_addr, sig1)
                    _wait_acq_sys_u32(my_free_addr, prev_ep)
                cute.arch.barrier()

                # Stage 2: Reduce own slice (+ optional fused residual + RMSNorm) and push to peers' slot 1.
                if cutlass.const_expr(self.has_norm):
                    smem_alloc = cutlass.utils.SmemAllocator()
                    storage = smem_alloc.allocate(self.shared_storage)
                    s_red = storage.red.get_tensor(cute.make_layout((16,)))
                    rows_per_rk = (cutlass.Int64(n_rows) + cutlass.Int64(self.ws - 1)) >> cutlass.Int64(self.ws_shift)
                    h_vec = cutlass.Int64(hidden) >> cutlass.Int64(3)
                    row_bytes = h_vec * cutlass.Int64(16)
                    my_row_off = rk64 * rows_per_rk
                    inv_h = cutlass.Float32(1.0) / cutlass.Float32(hidden)
                    eps_f32 = cutlass.Float32(eps)
                    warp_id = tidx >> 5
                    lane_id = tidx & 31
                    s0 = cutlass.Int64(0 if 0 < self.rk else 0)
                    s1 = cutlass.Int64(1 if 1 < self.rk else 0)
                    s2 = cutlass.Int64(2 if 2 < self.rk else 1)
                    s3 = cutlass.Int64(3 if 3 < self.rk else 2)
                    s4 = cutlass.Int64(4 if 4 < self.rk else 3)
                    s5 = cutlass.Int64(5 if 5 < self.rk else 4)
                    s6 = cutlass.Int64(6 if 6 < self.rk else 5)
                    s7 = cutlass.Int64(7 if 7 < self.rk else 6)
                    r = pid
                    while r < rows_per_rk:
                        row_valid = (my_row_off + r) < cutlass.Int64(n_rows)
                        r_loc_vec = r * h_vec
                        r_g_bo = (my_row_off + r) * row_bytes
                        sq = cutlass.Float32(0.0)
                        c0_valid = row_valid and (tid < h_vec)
                        v0_0 = cutlass.Float32(0.0); v0_1 = cutlass.Float32(0.0)
                        v0_2 = cutlass.Float32(0.0); v0_3 = cutlass.Float32(0.0)
                        v0_4 = cutlass.Float32(0.0); v0_5 = cutlass.Float32(0.0)
                        v0_6 = cutlass.Float32(0.0); v0_7 = cutlass.Float32(0.0)
                        if c0_valid:
                            lo = (r_loc_vec + tid) * cutlass.Int64(16)
                            gb = r_g_bo + tid * cutlass.Int64(16)
                            ra = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 0) else _ld_cg_v4_u32(my_rs + s0 * slice_bytes + lo)
                            rb = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 1) else _ld_cg_v4_u32(my_rs + s1 * slice_bytes + lo)
                            rc = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 2) else _ld_cg_v4_u32(my_rs + s2 * slice_bytes + lo)
                            rd = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 3) else _ld_cg_v4_u32(my_rs + s3 * slice_bytes + lo)
                            re = ra; rf = ra; rg = ra; rh = ra
                            if cutlass.const_expr(self.ws == 8):
                                re = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 4) else _ld_cg_v4_u32(my_rs + s4 * slice_bytes + lo)
                                rf = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 5) else _ld_cg_v4_u32(my_rs + s5 * slice_bytes + lo)
                                rg = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 6) else _ld_cg_v4_u32(my_rs + s6 * slice_bytes + lo)
                                rh = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 7) else _ld_cg_v4_u32(my_rs + s7 * slice_bytes + lo)
                            q0, q1, q2, q3 = _reduce_v4_tree(self.ws, ra, rb, rc, rd, re, rf, rg, rh)
                            if cutlass.const_expr(self.has_res):
                                rv0, rv1, rv2, rv3 = _ld_cs_v4_u32(res_ptr + gb)
                                q0 = _bf16x2_add(q0, rv0); q1 = _bf16x2_add(q1, rv1)
                                q2 = _bf16x2_add(q2, rv2); q3 = _bf16x2_add(q3, rv3)
                            v0_0, v0_1, v0_2, v0_3, v0_4, v0_5, v0_6, v0_7 = _unpack_v4_to_f32_8(q0, q1, q2, q3)
                            sq = sq + _sum_sq_8(v0_0, v0_1, v0_2, v0_3, v0_4, v0_5, v0_6, v0_7)

                        tid1 = tid + cutlass.Int64(512)
                        c1_valid = row_valid and (tid1 < h_vec)
                        v1_0 = cutlass.Float32(0.0); v1_1 = cutlass.Float32(0.0)
                        v1_2 = cutlass.Float32(0.0); v1_3 = cutlass.Float32(0.0)
                        v1_4 = cutlass.Float32(0.0); v1_5 = cutlass.Float32(0.0)
                        v1_6 = cutlass.Float32(0.0); v1_7 = cutlass.Float32(0.0)
                        if c1_valid:
                            lo1 = (r_loc_vec + tid1) * cutlass.Int64(16)
                            gb1 = r_g_bo + tid1 * cutlass.Int64(16)
                            ra = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 0) else _ld_cg_v4_u32(my_rs + s0 * slice_bytes + lo1)
                            rb = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 1) else _ld_cg_v4_u32(my_rs + s1 * slice_bytes + lo1)
                            rc = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 2) else _ld_cg_v4_u32(my_rs + s2 * slice_bytes + lo1)
                            rd = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 3) else _ld_cg_v4_u32(my_rs + s3 * slice_bytes + lo1)
                            re = ra; rf = ra; rg = ra; rh = ra
                            if cutlass.const_expr(self.ws == 8):
                                re = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 4) else _ld_cg_v4_u32(my_rs + s4 * slice_bytes + lo1)
                                rf = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 5) else _ld_cg_v4_u32(my_rs + s5 * slice_bytes + lo1)
                                rg = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 6) else _ld_cg_v4_u32(my_rs + s6 * slice_bytes + lo1)
                                rh = _ld_cs_v4_u32(inp_ptr + gb1) if cutlass.const_expr(self.rk == 7) else _ld_cg_v4_u32(my_rs + s7 * slice_bytes + lo1)
                            q0, q1, q2, q3 = _reduce_v4_tree(self.ws, ra, rb, rc, rd, re, rf, rg, rh)
                            if cutlass.const_expr(self.has_res):
                                rv0, rv1, rv2, rv3 = _ld_cs_v4_u32(res_ptr + gb1)
                                q0 = _bf16x2_add(q0, rv0); q1 = _bf16x2_add(q1, rv1)
                                q2 = _bf16x2_add(q2, rv2); q3 = _bf16x2_add(q3, rv3)
                            v1_0, v1_1, v1_2, v1_3, v1_4, v1_5, v1_6, v1_7 = _unpack_v4_to_f32_8(q0, q1, q2, q3)
                            sq = sq + _sum_sq_8(v1_0, v1_1, v1_2, v1_3, v1_4, v1_5, v1_6, v1_7)

                        # Deterministic warp -> CTA sum reduction
                        sq = sq + _shfl_bfly_f32(sq, cutlass.Int32(16))
                        sq = sq + _shfl_bfly_f32(sq, cutlass.Int32(8))
                        sq = sq + _shfl_bfly_f32(sq, cutlass.Int32(4))
                        sq = sq + _shfl_bfly_f32(sq, cutlass.Int32(2))
                        sq = sq + _shfl_bfly_f32(sq, cutlass.Int32(1))
                        if lane_id == 0:
                            s_red[warp_id] = sq
                        cute.arch.barrier()
                        if warp_id == 0:
                            wval = s_red[lane_id] if lane_id < 16 else cutlass.Float32(0.0)
                            wval = wval + _shfl_bfly_f32(wval, cutlass.Int32(8))
                            wval = wval + _shfl_bfly_f32(wval, cutlass.Int32(4))
                            wval = wval + _shfl_bfly_f32(wval, cutlass.Int32(2))
                            wval = wval + _shfl_bfly_f32(wval, cutlass.Int32(1))
                            if lane_id == 0:
                                s_red[0] = _rsqrt_rn(wval * inv_h + eps_f32)
                        cute.arch.barrier()
                        rstd = s_red[0]

                        if c0_valid:
                            lo = (r_loc_vec + tid) * cutlass.Int64(16)
                            gb = r_g_bo + tid * cutlass.Int64(16)
                            w0, w1, w2, w3 = _ld_nc_v4_u32(nw_ptr + tid * cutlass.Int64(16))
                            n0, n1, n2, n3, n4, n5, n6, n7 = _apply_norm_8(
                                v0_0, v0_1, v0_2, v0_3, v0_4, v0_5, v0_6, v0_7,
                                w0, w1, w2, w3, rstd, self.zc,
                            )
                            oq0, oq1, oq2, oq3 = _pack_f32_8_to_v4(n0, n1, n2, n3, n4, n5, n6, n7)
                            _st_cs_v4_u32(out_ptr + gb, oq0, oq1, oq2, oq3)
                            for step in cutlass.range_constexpr(1, self.ws):
                                peer = (self.rk + step) % self.ws
                                src_slot = self.rk if self.rk < peer else (self.rk - 1)
                                _st_cg_v4_u32(ag_ptrs[peer] + cutlass.Int64(src_slot) * slice_bytes + lo, oq0, oq1, oq2, oq3)
                        if c1_valid:
                            lo1 = (r_loc_vec + tid1) * cutlass.Int64(16)
                            gb1 = r_g_bo + tid1 * cutlass.Int64(16)
                            w0, w1, w2, w3 = _ld_nc_v4_u32(nw_ptr + tid1 * cutlass.Int64(16))
                            n0, n1, n2, n3, n4, n5, n6, n7 = _apply_norm_8(
                                v1_0, v1_1, v1_2, v1_3, v1_4, v1_5, v1_6, v1_7,
                                w0, w1, w2, w3, rstd, self.zc,
                            )
                            oq0, oq1, oq2, oq3 = _pack_f32_8_to_v4(n0, n1, n2, n3, n4, n5, n6, n7)
                            _st_cs_v4_u32(out_ptr + gb1, oq0, oq1, oq2, oq3)
                            for step in cutlass.range_constexpr(1, self.ws):
                                peer = (self.rk + step) % self.ws
                                src_slot = self.rk if self.rk < peer else (self.rk - 1)
                                _st_cg_v4_u32(ag_ptrs[peer] + cutlass.Int64(src_slot) * slice_bytes + lo1, oq0, oq1, oq2, oq3)
                        cute.arch.barrier()
                        r = r + cutlass.Int64(self.ctas)
                else:
                    my_g_start = rk64 * slice_vecs
                    s0 = cutlass.Int64(0 if 0 < self.rk else 0)
                    s1 = cutlass.Int64(1 if 1 < self.rk else 0)
                    s2 = cutlass.Int64(2 if 2 < self.rk else 1)
                    s3 = cutlass.Int64(3 if 3 < self.rk else 2)
                    s4 = cutlass.Int64(4 if 4 < self.rk else 3)
                    s5 = cutlass.Int64(5 if 5 < self.rk else 4)
                    s6 = cutlass.Int64(6 if 6 < self.rk else 5)
                    s7 = cutlass.Int64(7 if 7 < self.rk else 6)
                    idx = idx0
                    while idx < slice_vecs:
                        gidx = my_g_start + idx
                        if gidx < n_vec:
                            lo = idx * cutlass.Int64(16)
                            gb = gidx * cutlass.Int64(16)
                            ra = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 0) else _ld_cg_v4_u32(my_rs + s0 * slice_bytes + lo)
                            rb = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 1) else _ld_cg_v4_u32(my_rs + s1 * slice_bytes + lo)
                            rc = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 2) else _ld_cg_v4_u32(my_rs + s2 * slice_bytes + lo)
                            rd = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 3) else _ld_cg_v4_u32(my_rs + s3 * slice_bytes + lo)
                            re = ra; rf = ra; rg = ra; rh = ra
                            if cutlass.const_expr(self.ws == 8):
                                re = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 4) else _ld_cg_v4_u32(my_rs + s4 * slice_bytes + lo)
                                rf = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 5) else _ld_cg_v4_u32(my_rs + s5 * slice_bytes + lo)
                                rg = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 6) else _ld_cg_v4_u32(my_rs + s6 * slice_bytes + lo)
                                rh = _ld_cs_v4_u32(inp_ptr + gb) if cutlass.const_expr(self.rk == 7) else _ld_cg_v4_u32(my_rs + s7 * slice_bytes + lo)
                            q0, q1, q2, q3 = _reduce_v4_tree(self.ws, ra, rb, rc, rd, re, rf, rg, rh)
                            for step in cutlass.range_constexpr(1, self.ws):
                                peer = (self.rk + step) % self.ws
                                src_slot = self.rk if self.rk < peer else (self.rk - 1)
                                _st_cg_v4_u32(ag_ptrs[peer] + cutlass.Int64(src_slot) * ag_slice_bytes + lo, q0, q1, q2, q3)
                            _store_v4_opt_res(out_ptr, res_ptr, gb, q0, q1, q2, q3, self.has_res)
                        idx = idx + stride_vec

                # Barrier 2: AG writes visible AND all ranks finished reading slot 0 (RS).
                cute.arch.barrier()
                if tidx < self.ws:
                    if tidx != self.rk:
                        _st_rel_sys_u32(peer_sig12_addr, sig2)
                        _wait_acq_sys_u32(my_sig12_addr, sig2)
                    else:
                        _st_cg_u32(ep_addr, slot_ep)
                cute.arch.barrier()
                cute.arch.griddepcontrol_launch_dependents()

                # Stage 3: Copy peers' slices from my_ag (slot 1) to out (+ optional res when !has_norm).
                if cutlass.const_expr(self.has_norm):
                    rows_per_rk_s3 = (cutlass.Int64(n_rows) + cutlass.Int64(self.ws - 1)) >> cutlass.Int64(self.ws_shift)
                    h_vec_s3 = cutlass.Int64(hidden) >> cutlass.Int64(3)
                    row_bytes_s3 = h_vec_s3 * cutlass.Int64(16)
                    tid1_s3 = tid + cutlass.Int64(512)
                    c0_s3 = tid < h_vec_s3
                    c1_s3 = tid1_s3 < h_vec_s3
                    for step in cutlass.range_constexpr(1, self.ws):
                        peer = (self.rk + step) % self.ws
                        src_slot = peer if peer < self.rk else (peer - 1)
                        src_base = my_ag + cutlass.Int64(src_slot) * slice_bytes
                        peer_row_off = cutlass.Int64(peer) * rows_per_rk_s3
                        r_s3 = pid
                        while r_s3 < rows_per_rk_s3:
                            if peer_row_off + r_s3 < cutlass.Int64(n_rows):
                                r_lo = r_s3 * h_vec_s3
                                r_gb = (peer_row_off + r_s3) * row_bytes_s3
                                if c0_s3:
                                    x0, x1, x2, x3 = _ld_cg_v4_u32(src_base + (r_lo + tid) * cutlass.Int64(16))
                                    _st_cs_v4_u32(out_ptr + r_gb + tid * cutlass.Int64(16), x0, x1, x2, x3)
                                if c1_s3:
                                    y0, y1, y2, y3 = _ld_cg_v4_u32(src_base + (r_lo + tid1_s3) * cutlass.Int64(16))
                                    _st_cs_v4_u32(out_ptr + r_gb + tid1_s3 * cutlass.Int64(16), y0, y1, y2, y3)
                            r_s3 = r_s3 + cutlass.Int64(self.ctas)
                else:
                    ag_has_res = self.has_res
                    for step in cutlass.range_constexpr(1, self.ws):
                        peer = (self.rk + step) % self.ws
                        pg_base = cutlass.Int64(peer) * slice_vecs
                        src_slot = peer if peer < self.rk else (peer - 1)
                        src_base = my_ag + cutlass.Int64(src_slot) * ag_slice_bytes
                        idx = idx0
                        while idx + stride_vec < slice_vecs and pg_base + idx + stride_vec < n_vec:
                            g0 = pg_base + idx
                            g1 = g0 + stride_vec
                            x0, x1, x2, x3 = _ld_cg_v4_u32(src_base + idx * cutlass.Int64(16))
                            y0, y1, y2, y3 = _ld_cg_v4_u32(src_base + (idx + stride_vec) * cutlass.Int64(16))
                            _store_v4_opt_res(out_ptr, res_ptr, g0 * cutlass.Int64(16), x0, x1, x2, x3, ag_has_res)
                            _store_v4_opt_res(out_ptr, res_ptr, g1 * cutlass.Int64(16), y0, y1, y2, y3, ag_has_res)
                            idx = idx + stride_vec * cutlass.Int64(2)
                        while idx < slice_vecs:
                            g = pg_base + idx
                            if g < n_vec:
                                x0, x1, x2, x3 = _ld_cg_v4_u32(src_base + idx * cutlass.Int64(16))
                                _store_v4_opt_res(out_ptr, res_ptr, g * cutlass.Int64(16), x0, x1, x2, x3, ag_has_res)
                            idx = idx + stride_vec

                if cutlass.const_expr(not self.has_norm):
                    if bidx == 0 and tid < tail_count:
                        tboff = (tail_start + tid) * cutlass.Int64(2)
                        t_base = my_ag + tail_off + tid * cutlass.Int64(2)
                        t0 = t_local if cutlass.const_expr(self.rk == 0) else _ld_cg_u16(t_base)
                        t1 = t_local if cutlass.const_expr(self.rk == 1) else _ld_cg_u16(t_base + cutlass.Int64(16))
                        t2 = t_local if cutlass.const_expr(self.rk == 2) else _ld_cg_u16(t_base + cutlass.Int64(32))
                        t3 = t_local if cutlass.const_expr(self.rk == 3) else _ld_cg_u16(t_base + cutlass.Int64(48))
                        q03 = _bf16x2_add(_bf16x2_add(t0, t1), _bf16x2_add(t2, t3))
                        acc = q03
                        if cutlass.const_expr(self.ws == 8):
                            t4 = t_local if cutlass.const_expr(self.rk == 4) else _ld_cg_u16(t_base + cutlass.Int64(64))
                            t5 = t_local if cutlass.const_expr(self.rk == 5) else _ld_cg_u16(t_base + cutlass.Int64(80))
                            t6 = t_local if cutlass.const_expr(self.rk == 6) else _ld_cg_u16(t_base + cutlass.Int64(96))
                            t7 = t_local if cutlass.const_expr(self.rk == 7) else _ld_cg_u16(t_base + cutlass.Int64(112))
                            acc = _bf16x2_add(q03, _bf16x2_add(_bf16x2_add(t4, t5), _bf16x2_add(t6, t7)))
                        if cutlass.const_expr(self.has_res):
                            acc = _bf16x2_add(acc, _ld_u16(res_ptr + tboff))
                        _st_u16(out_ptr + tboff, acc)

                # Non-blocking per-CTA deferred s1_free release (0 wait on exit, 0 atomic contention).
                cute.arch.barrier()
                if tidx < self.ws and tidx != self.rk:
                    _st_rel_sys_u32(peer_free_addr, slot_ep)

        ns = cute.sym_int()
        m_inp = fake_tensor(cutlass.BFloat16, (ns,), divisibility=16, leading_dim=0)
        m_out = fake_tensor(cutlass.BFloat16, (ns,), divisibility=16, leading_dim=0)
        m_res = fake_tensor(cutlass.BFloat16, (ns,), divisibility=16, leading_dim=0)
        m_nw = fake_tensor(cutlass.BFloat16, (cute.sym_int(),), divisibility=16, leading_dim=0)
        m_meta = fake_tensor(cutlass.Int64, (24,), divisibility=1, leading_dim=0)
        m_ep = fake_tensor(cutlass.Int32, (n_ctas,), divisibility=1, leading_dim=0)
        return cute.compile(
            _Sm100P2p2Slot1TileKernel(),
            m_inp, m_out, m_res, m_nw, m_meta, m_ep,
            cutlass.Int32(0), cutlass.Int32(0), cutlass.Float32(1e-6),
            make_fake_stream(),
            options=cute_compile_options("--enable-tvm-ffi"),
        )

    compiled = load_or_compile_cute_aot(
        key_parts=(
            "sm100_p2p_2slot_1tile_v4",
            world_size,
            rank,
            n_ctas,
            num_threads,
            int(has_residual),
            int(has_rmsnorm),
            int(zero_centered),
        ),
        source_files=(Path(__file__),),
        compile_options=cute_compile_options("--enable-tvm-ffi"),
        enable_tvm_ffi=True,
        build_fn=_build,
    )
    return compiled


def _get_sm100_p2p_2slot_runner(
    world_size: int,
    rank: int,
    n_ctas: int,
    num_threads: int,
    *,
    has_residual: bool,
    has_rmsnorm: bool,
    zero_centered: bool,
) -> Callable[..., None]:
    key = (world_size, rank, n_ctas, num_threads, has_residual, has_rmsnorm, zero_centered)
    runner = _P2P_2SLOT_CACHE.get(key)
    if runner is not None:
        return runner
    with _P2P_2SLOT_LOCK:
        runner = _P2P_2SLOT_CACHE.get(key)
        if runner is None:
            runner = _compile_sm100_p2p_2slot_1tile_runner(
                world_size, rank, n_ctas, num_threads,
                has_residual=has_residual,
                has_rmsnorm=has_rmsnorm,
                zero_centered=zero_centered,
            )
            _P2P_2SLOT_CACHE[key] = runner
        return runner


def p2p_allreduce_2slot_1tile_into(
    ring: SymmSlotRing,
    inp: torch.Tensor,
    out: torch.Tensor,
    elem_count: int,
    *,
    residual: torch.Tensor | None = None,
    n_ctas: int | None = None,
    num_threads: int = 512,
) -> None:
    """Execute 0-ULP 2-slot single-tile RS+AG (auto-chunks when > ~22.8 MiB on TP=8)."""
    if elem_count == 0:
        return
    torch.cuda.set_device(inp.device)
    pool = ring.pool
    ws = pool.world_size
    if ring.num_slots != 2 or ring._sig_bytes < SYMM_P3_2SLOT_SIG_BYTES:
        raise ValueError("p2p_allreduce_2slot_1tile_into requires a get_p2p_2slot_ring() ring")
    n_ctas_eff = (
        _sm100_ar_ctas_for_device(inp.device, is_cross_host=bool(getattr(pool, "is_cross_host", False)))
        if n_ctas is None
        else int(n_ctas)
    )
    bound_ctas = getattr(ring, "_p2p_2slot_bound_ctas", None)
    if bound_ctas is not None and bound_ctas != n_ctas_eff:
        raise ValueError(f"2-slot ring bound to n_ctas={bound_ctas}, got {n_ctas_eff}")
    ring._p2p_2slot_bound_ctas = n_ctas_eff  # type: ignore[attr-defined]
    has_res = residual is not None
    runner = _get_sm100_p2p_2slot_runner(
        ws, pool.rank, n_ctas_eff, num_threads,
        has_residual=has_res, has_rmsnorm=False, zero_centered=False,
    )
    meta = ring.meta_ptrs_dev
    ep_v = ring.epoch_dev[:n_ctas_eff]
    inp_1d = inp.contiguous().view(-1)[:elem_count] if not inp.is_contiguous() else inp.view(-1)[:elem_count]
    out_1d = out.view(-1)[:elem_count]
    res_1d = (
        (residual.contiguous().view(-1)[:elem_count] if not residual.is_contiguous() else residual.view(-1)[:elem_count])
        if has_res
        else out_1d
    )
    max_slice_bytes = ((ring.slot_bytes - 256) // (ws - 1)) & ~255
    max_tile_elems = (max_slice_bytes // 2) * ws
    off = 0
    while off < elem_count:
        chunk = min(max_tile_elems, elem_count - off)
        ic = inp_1d[off : off + chunk]
        oc = out_1d[off : off + chunk]
        rc = res_1d[off : off + chunk] if has_res else oc
        runner(ic, oc, rc, oc, meta, ep_v, 0, 0, 1e-6)
        off += chunk


def p2p_allreduce_residual_rmsnorm_into(
    ring: SymmSlotRing,
    inp: torch.Tensor,
    out: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    eps: float = 1e-6,
    zero_centered: bool = False,
    n_ctas: int | None = None,
) -> None:
    """Fused 1-launch 2-slot RS+AG with Stage-2 row-sharded residual add + RMSNorm (TP in {4, 8})."""
    m, h = int(inp.shape[0]), int(inp.shape[1])
    if m == 0:
        return
    torch.cuda.set_device(inp.device)
    pool = ring.pool
    ws = pool.world_size
    if ring.num_slots != 2 or ring._sig_bytes < SYMM_P3_2SLOT_SIG_BYTES:
        raise ValueError("p2p_allreduce_residual_rmsnorm_into requires a get_p2p_2slot_ring() ring")
    if h % 8 != 0 or h > 8192:
        raise ValueError(f"Unsupported shape ({m}, {h}) for world_size={ws} fused Stage-2 RMSNorm")
    n_ctas_eff = (
        _sm100_ar_ctas_for_device(inp.device, is_cross_host=bool(getattr(pool, "is_cross_host", False)))
        if n_ctas is None
        else int(n_ctas)
    )
    bound_ctas = getattr(ring, "_p2p_2slot_bound_ctas", None)
    if bound_ctas is not None and bound_ctas != n_ctas_eff:
        raise ValueError(f"2-slot ring bound to n_ctas={bound_ctas}, got {n_ctas_eff}")
    ring._p2p_2slot_bound_ctas = n_ctas_eff  # type: ignore[attr-defined]
    has_res = residual is not None
    runner = _get_sm100_p2p_2slot_runner(
        ws, pool.rank, n_ctas_eff, 512,
        has_residual=has_res, has_rmsnorm=True, zero_centered=zero_centered,
    )
    meta = ring.meta_ptrs_dev
    ep_v = ring.epoch_dev[:n_ctas_eff]
    inp_c = inp if inp.is_contiguous() else inp.contiguous()
    out_c = out if out.is_contiguous() else out.contiguous()
    nw_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    res_c = (residual if residual.is_contiguous() else residual.contiguous()) if has_res else out_c
    max_slice_bytes = ((ring.slot_bytes - 256) // (ws - 1)) & ~255
    max_rows_per_rk = max(1, max_slice_bytes // (h * 2))
    max_chunk_rows = max_rows_per_rk * ws
    r0 = 0
    while r0 < m:
        r1 = min(m, r0 + max_chunk_rows)
        cm = r1 - r0
        runner(
            inp_c[r0:r1].view(-1),
            out_c[r0:r1].view(-1),
            res_c[r0:r1].view(-1),
            nw_c.view(-1),
            meta,
            ep_v,
            cm,
            h,
            float(eps),
        )
        r0 = r1
    if out_c is not out:
        out.copy_(out_c)


# ---------------------------------------------------------------------------
# Single-Pass Fused Post-Expand + Unweighted RMSNorm & Zero-Copy GR Wrapper
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=["M"])
def _fused_mhc_post_expand_rms_k4_kernel(
    X_PTR,
    RES_PTR,
    POST_PTR,
    COMB_PTR,
    NEXT_PRE_PTR,
    OUT_H_PTR,
    OUT_NORM_PTR,
    M,
    D,
    EPS,
    BLOCK_D: tl.constexpr,
):
    """Single-pass 1-CTA/token fused hc_post(K=4) + next_x BF16 round + FP32 unweighted RMSNorm."""
    t = tl.program_id(0).to(tl.int64)
    if t >= (M + tl.zeros((), dtype=tl.int64)):
        return
    d64 = D + tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < d64
    base = t * (4 * d64) + cols
    s = tl.load(X_PTR + t * d64 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r0 = tl.load(RES_PTR + base + 0 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r1 = tl.load(RES_PTR + base + 1 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r2 = tl.load(RES_PTR + base + 2 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r3 = tl.load(RES_PTR + base + 3 * d64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    po = POST_PTR + t * 4
    cb = COMB_PTR + t * 16
    np_ptr = NEXT_PRE_PTR + t * 4
    next_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for h in tl.static_range(4):
        ph = tl.load(po + h).to(tl.float32)
        c0 = tl.load(cb + 0 * 4 + h).to(tl.float32)
        c1 = tl.load(cb + 1 * 4 + h).to(tl.float32)
        c2 = tl.load(cb + 2 * 4 + h).to(tl.float32)
        c3 = tl.load(cb + 3 * 4 + h).to(tl.float32)
        y = ph * s + (((c0 * r0 + c1 * r1) + c2 * r2) + c3 * r3)
        y_cast = y.to(OUT_H_PTR.dtype.element_ty)
        tl.store(OUT_H_PTR + base + h * d64, y_cast, mask=mask)
        np_h = tl.load(np_ptr + h).to(tl.float32)
        y_f32 = y_cast.to(tl.float32)
        next_acc = (np_h * y_f32) if h == 0 else (next_acc + np_h * y_f32)
    nx_f32 = tl.where(mask, next_acc.to(OUT_H_PTR.dtype.element_ty).to(tl.float32), 0.0)
    total_sq = tl.sum(tl.sum(tl.reshape(nx_f32 * nx_f32, (BLOCK_D // 512, 512)), axis=1), axis=0)
    rstd = tl.math.rsqrt(tl.div_rn(total_sq, tl.full((), D, tl.float32)) + EPS)
    tl.store(OUT_NORM_PTR + t * d64 + cols, nx_f32 * rstd, mask=mask)


def fused_mhc_post_expand_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    next_pre_mix: torch.Tensor,
    *,
    eps: float = 1e-6,
    out_h: torch.Tensor | None = None,
    out_norm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused ``mhc_post_expand_with_next_x`` + ``mhc_unweighted_rms_norm`` (K=4)."""
    m, k, d = int(residual.shape[0]), int(residual.shape[1]), int(residual.shape[2])
    if k != 4:
        raise ValueError(f"fused_mhc_post_expand_rms_norm requires K=4, got {k}")
    h_buf = torch.empty_like(residual) if out_h is None else out_h
    n_buf = torch.empty((m, d), dtype=torch.float32, device=x.device) if out_norm is None else out_norm
    if m == 0:
        return h_buf, n_buf
    block_d = max(512, triton.next_power_of_2(d))
    num_warps = 8 if block_d >= 2048 else 4
    with torch.cuda.device(x.device):
        _fused_mhc_post_expand_rms_k4_kernel[(m,)](
            x, residual, post, comb, next_pre_mix, h_buf, n_buf,
            m, d, float(eps), BLOCK_D=block_d, num_warps=num_warps,
        )
    return h_buf, n_buf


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
    "SYMM_P3_2SLOT_MAX_SLOT_BYTES",
    "SYMM_P3_2SLOT_SIG_BYTES",
    "SYMM_SIG_BF16_ELEMS",
    "SYMM_SIG_BYTES",
    "SYMM_SIG_INT32_WORDS",
    "SYMM_SLOT_ALIGN_BYTES",
    "SYMM_SLOT_ALIGN_ELEMS",
    "SYMM_SM100_AR_CTAS",
    "SYMM_SM100_AR_THREADS",
    "SymmMulticastPool",
    "SymmP2PPool",
    "SymmSlotRing",
    "align_up",
    "apply_then_p2p_allreduce_overlap",
    "bounded_all_gather_fallback",
    "canonical_bf16_tree_reduce",
    "canonical_tree_reduce_kernel",
    "compute_bounded_comm_chunk_rows",
    "compute_symm_chunk_rows",
    "fused_mhc_post_expand_rms_norm",
    "get_p2p_2slot_ring",
    "launch_tree_reduce",
    "load_and_reduce_bf16_tree",
    "load_and_reduce_tree",
    "p2p_allreduce_2slot_1tile_into",
    "p2p_allreduce_bwd_sharp_into",
    "p2p_allreduce_into",
    "p2p_allreduce_residual_rmsnorm_into",
    "p2p_allreduce_then_apply_overlap",
    "p2p_reduce_slot_into",
    "p2p_sys_barrier",
    "p2p_tree_reduce_kernel",
    "pad8",
]
