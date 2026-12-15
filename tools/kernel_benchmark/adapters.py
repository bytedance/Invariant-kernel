# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Benchmark adapter dispatch, explicit Prepared memory accounting, and tensor digests (CPU-only imports)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import inspect
from pathlib import Path

from ._bases import Unsupported
from .contract import digest
from . import gdn as gdn_adapter, leaves, registry


def provider_modules(provider, case):
    """Modules whose files must all be pinned; the first is the reported provider_file."""
    hook = registry.hook(registry.entry(case["family"], case.get("model")), "provider_modules")
    if hook is None:
        raise ValueError(f"no provider_modules hook registered for {case['family']}/{case.get('model')}")
    return hook(provider, case)


def _tensor_storage_entry(obj):
    """Return (storage_key, nbytes, is_cuda) for a PyTorch or mocked tensor, else None."""
    if obj is None or isinstance(obj, (int, float, bool, str, bytes, bytearray, memoryview)):
        return None
    if inspect.ismodule(obj) or inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismethod(obj):
        return None
    if getattr(type(obj), "__module__", "").startswith("numpy"):
        return None
    dev = getattr(obj, "device", None)
    dev_type = getattr(dev, "type", str(dev) if dev is not None else "")
    is_cuda = (dev_type == "cuda") or str(dev_type).startswith("cuda:") or bool(getattr(obj, "is_cuda", False))
    us_fn = getattr(obj, "untyped_storage", None)
    if callable(us_fn):
        try:
            st = us_fn()
            ptr = int(st.data_ptr()) if callable(getattr(st, "data_ptr", None)) else int(getattr(st, "data_ptr", 0) or 0)
            nb = int(st.nbytes()) if callable(getattr(st, "nbytes", None)) else int(getattr(st, "nbytes", 0))
            key = ("ptr", str(dev), ptr) if ptr else ("storage_id", id(st))
            return key, max(0, nb), is_cuda
        except Exception:
            pass
    dp_attr = getattr(obj, "data_ptr", None)
    has_shape_api = callable(getattr(obj, "numel", None)) and callable(getattr(obj, "element_size", None))
    has_mock_bytes = dp_attr is not None and isinstance(getattr(obj, "nbytes", None), int)
    if not (has_shape_api or has_mock_bytes):
        return None
    ptr = int(dp_attr()) if callable(dp_attr) else (int(dp_attr) if isinstance(dp_attr, int) else 0)
    if isinstance(getattr(obj, "nbytes", None), int):
        nb = int(obj.nbytes)
    else:
        nb = int(obj.numel()) * int(obj.element_size())
    key = ("ptr", str(dev), ptr) if ptr else ("obj_id", id(obj))
    return key, max(0, nb), is_cuda


def _collect_storages(root, *, out=None, seen=None):
    """Walk explicit data containers and state/workspace objects (never functions or closures)."""
    if out is None:
        out = {}
    if seen is None:
        seen = set()
    if root is None or isinstance(root, (int, float, bool, str, bytes, bytearray, memoryview)):
        return out
    if inspect.ismodule(root) or inspect.isclass(root) or inspect.isfunction(root) or inspect.ismethod(root):
        return out
    oid = id(root)
    if oid in seen:
        return out
    entry = _tensor_storage_entry(root)
    if entry is not None:
        key, nb, is_cuda = entry
        prev = out.get(key)
        if prev is None or nb > prev[0]:
            out[key] = (nb, is_cuda)
        return out
    seen.add(oid)
    if isinstance(root, dict):
        for v in root.values():
            _collect_storages(v, out=out, seen=seen)
        return out
    if isinstance(root, (list, tuple, set, frozenset)):
        for item in root:
            _collect_storages(item, out=out, seen=seen)
        return out
    if getattr(type(root), "__module__", "") != "builtins":
        odict = getattr(root, "__dict__", None)
        if isinstance(odict, dict):
            _collect_storages(odict, out=out, seen=seen)
        slots = getattr(type(root), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for attr in slots:
            if hasattr(root, attr):
                _collect_storages(getattr(root, attr), out=out, seen=seen)
    return out


def _collect_grad_fn_storages(grad_fn, out, seen_nodes):
    stack = [grad_fn]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen_nodes:
            continue
        seen_nodes.add(id(node))
        names = dir(node)
        if "saved_tensors" in names:
            try:
                st = getattr(node, "saved_tensors")
                if isinstance(st, (tuple, list)):
                    _collect_storages(st, out=out)
            except Exception:
                pass
        for attr in names:
            if attr.startswith("_saved_") and not attr.endswith("_symints"):
                try:
                    val = getattr(node, attr)
                except Exception:
                    continue
                _collect_storages(val, out=out)
        for nxt in getattr(node, "next_functions", ()) or ():
            if isinstance(nxt, tuple) and nxt:
                stack.append(nxt[0])


def _collect_saved_storages(root, *, out=None, seen=None, seen_nodes=None):
    """Collect storages from an explicit B-mode saved state (tensors, containers, stand-in ctx, or autograd output)."""
    if out is None:
        out = {}
    if seen is None:
        seen = set()
    if seen_nodes is None:
        seen_nodes = set()
    if root is None or isinstance(root, (int, float, bool, str, bytes, bytearray, memoryview)):
        return out
    if inspect.ismodule(root) or inspect.isclass(root) or inspect.isfunction(root) or inspect.ismethod(root):
        return out
    oid = id(root)
    if oid in seen:
        return out
    entry = _tensor_storage_entry(root)
    if entry is not None:
        key, nb, is_cuda = entry
        prev = out.get(key)
        if prev is None or nb > prev[0]:
            out[key] = (nb, is_cuda)
        grad_fn = getattr(root, "grad_fn", None)
        if grad_fn is not None:
            _collect_grad_fn_storages(grad_fn, out, seen_nodes)
        return out
    seen.add(oid)
    if isinstance(root, dict):
        for v in root.values():
            _collect_saved_storages(v, out=out, seen=seen, seen_nodes=seen_nodes)
        return out
    if isinstance(root, (list, tuple, set, frozenset)):
        for item in root:
            _collect_saved_storages(item, out=out, seen=seen, seen_nodes=seen_nodes)
        return out
    st = getattr(root, "saved_tensors", None)
    if isinstance(st, (tuple, list)):
        _collect_saved_storages(st, out=out, seen=seen, seen_nodes=seen_nodes)
    if getattr(type(root), "__module__", "") != "builtins":
        odict = getattr(root, "__dict__", None)
        if isinstance(odict, dict):
            _collect_saved_storages(odict, out=out, seen=seen, seen_nodes=seen_nodes)
        slots = getattr(type(root), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for attr in slots:
            if hasattr(root, attr):
                _collect_saved_storages(getattr(root, attr), out=out, seen=seen, seen_nodes=seen_nodes)
    return out


def _sum_storage_bytes(storage_map, *, prefer_cuda):
    return sum(nb for nb, is_cuda in storage_map.values() if (is_cuda if prefer_cuda else True))


def unique_storage_bytes(obj, *, skip_workspaces=False):
    """Deduplicated backing storage bytes across tensors reachable from `obj` (CUDA-preferred, CPU/mock fallback)."""
    del skip_workspaces
    storages = _collect_storages(obj)
    has_cuda = any(is_cuda for _, is_cuda in storages.values())
    return _sum_storage_bytes(storages, prefer_cuda=has_cuda)


def tensor_logical_bytes(tensors):
    """Logical output/tensor bytes (`numel * element_size` or mock `nbytes`), independent of storage aliasing."""
    if tensors is None:
        return 0
    if _tensor_storage_entry(tensors) is not None:
        tensors = (tensors,)
    total = 0
    for t in tensors:
        if t is None:
            continue
        if callable(getattr(t, "numel", None)) and callable(getattr(t, "element_size", None)):
            total += int(t.numel()) * int(t.element_size())
        elif isinstance(getattr(t, "nbytes", None), int):
            total += int(t.nbytes)
    return max(0, total)


def prepared_memory_footprint(prepared):
    """Compute deduplicated single-call input, B-mode saved-state, and total rotated prepared tensor bytes.

    Uses explicit `Prepared` fields (`inputs`, `all_inputs`, `saved_state`, `saved_states`,
    `workspaces`, `reset_buffers`, `prepared_buffers`) plus explicit callable metadata attributes
    (`_saved_state`, `_workspaces`, `_prepared_buffers`, `_reset_state`) with zero closure scraping.
    """
    runs = getattr(prepared, "runs", None) or ([prepared.run] if getattr(prepared, "run", None) is not None else [])
    run0 = runs[0] if runs else getattr(prepared, "run", None)
    resets = getattr(prepared, "resets", None) or ()
    reset0 = resets[0] if resets else getattr(run0, "reset", None)
    inputs0 = getattr(prepared, "inputs", None)
    all_inputs = getattr(prepared, "all_inputs", None)
    mut0 = getattr(prepared, "mutable_input", None)
    mut_list = getattr(prepared, "mutable_inputs", None) or ()

    # 1. Persistent workspaces explicitly excluded from inputs and prepared_tensors_bytes.
    ws_map = {}
    _collect_storages(getattr(prepared, "workspaces", None), out=ws_map)
    for r in runs:
        _collect_storages(getattr(r, "_workspaces", None), out=ws_map)

    # 2. Single-call copy-0 inputs.
    in0_map = {}
    _collect_storages(inputs0, out=in0_map)
    _collect_storages(mut0, out=in0_map)
    if mut_list:
        _collect_storages(mut_list[0], out=in0_map)
    for k in ws_map:
        in0_map.pop(k, None)

    # 3. Copy-0 reset/bind-time buffers (counted in prepared_tensors_bytes, not single_input_bytes/saved_state_bytes).
    reset0_map = {}
    reset_bufs = getattr(prepared, "reset_buffers", None)
    if reset_bufs is not None:
        if isinstance(reset_bufs, list) and len(reset_bufs) == len(runs) and runs:
            _collect_storages(reset_bufs[0], out=reset0_map)
        else:
            _collect_storages(reset_bufs, out=reset0_map)
    if reset0 is not None:
        _collect_storages(getattr(reset0, "_reset_state", None), out=reset0_map)
    prep_bufs = getattr(prepared, "prepared_buffers", None)
    if prep_bufs is not None:
        if isinstance(prep_bufs, list) and len(prep_bufs) == len(runs) and runs:
            _collect_storages(prep_bufs[0], out=reset0_map)
        else:
            _collect_storages(prep_bufs, out=reset0_map)
    _collect_storages(getattr(run0, "_prepared_buffers", None), out=reset0_map)
    for k in list(reset0_map):
        if k in in0_map or k in ws_map:
            del reset0_map[k]

    # 4. Copy-0 B-mode forward-saved state, deduplicated against copy-0 inputs, reset buffers, and workspaces.
    saved_obj0 = getattr(prepared, "saved_state", None)
    saved_list = getattr(prepared, "saved_states", None)
    if saved_obj0 is None:
        if saved_list:
            saved_obj0 = saved_list[0]
        elif run0 is not None:
            saved_obj0 = getattr(run0, "_saved_state", None)
    saved_raw0 = _collect_saved_storages(saved_obj0)
    saved0_map = {
        k: v for k, v in saved_raw0.items()
        if k not in in0_map and k not in reset0_map and k not in ws_map
    }

    # 5. Total rotated prepared tensors across all copies (inputs + saved states + reset/bind buffers, minus workspaces).
    all_map = dict(in0_map)
    all_map.update(saved0_map)
    all_map.update(reset0_map)
    _collect_storages(all_inputs, out=all_map)
    _collect_storages(mut_list, out=all_map)
    _collect_saved_storages(saved_list, out=all_map)
    _collect_storages(reset_bufs, out=all_map)
    _collect_storages(prep_bufs, out=all_map)
    for r in runs:
        _collect_saved_storages(getattr(r, "_saved_state", None), out=all_map)
        _collect_storages(getattr(r, "_prepared_buffers", None), out=all_map)
    for rst in resets:
        _collect_storages(getattr(rst, "_reset_state", None), out=all_map)
    for k in ws_map:
        all_map.pop(k, None)

    has_cuda = any(is_cuda for _, is_cuda in all_map.values())
    explicit_single = getattr(prepared, "single_input_bytes", None)
    explicit_saved = getattr(prepared, "saved_state_bytes", None)
    single_bytes = (
        int(explicit_single)
        if explicit_single is not None
        else _sum_storage_bytes(in0_map, prefer_cuda=has_cuda)
    )
    saved_bytes = (
        int(explicit_saved)
        if (explicit_saved is not None and int(explicit_saved) > 0)
        else _sum_storage_bytes(saved0_map, prefer_cuda=has_cuda)
    )
    prepared_bytes = _sum_storage_bytes(all_map, prefer_cuda=has_cuda)
    return {
        "single_input_bytes": max(0, single_bytes),
        "saved_state_bytes": max(0, saved_bytes),
        "prepared_tensors_bytes": max(0, prepared_bytes),
    }


def compute_single_input_bytes(prepared):
    return prepared_memory_footprint(prepared)["single_input_bytes"]


def compute_saved_state_bytes(prepared):
    return prepared_memory_footprint(prepared)["saved_state_bytes"]


@dataclass
class Prepared:
    run: object             # copy 0; eager probes and validation
    inputs: dict
    mutable_input: object
    route: dict
    provider_file: str
    input_digest: str
    runs: list = None       # one bound invocation per separately allocated input copy
    mutable_inputs: list = None
    resets: list = None     # per copy: restores the state a stateful body mutates in place (inside both timed graphs, cancels in the difference)
    repeat: int = 1         # known-ratio control: complete cold calls per timed invocation
    all_inputs: list = None         # explicit per-copy device input dicts across rotated copies
    saved_state: object = None      # explicit copy-0 B-mode forward-saved state
    saved_states: list = None       # explicit per-copy B-mode forward-saved states
    workspaces: object = None       # explicit persistent workspaces excluded from prepared_tensors_bytes
    reset_buffers: object = None    # explicit state-reset work buffers (per copy or shared)
    prepared_buffers: object = None # explicit bind-time per-copy output/scratch buffers
    single_input_bytes: int | None = None
    saved_state_bytes: int = 0

    def __post_init__(self):
        foot = prepared_memory_footprint(self)
        if self.single_input_bytes is None:
            self.single_input_bytes = foot["single_input_bytes"]
        if not self.saved_state_bytes:
            self.saved_state_bytes = foot["saved_state_bytes"]


def tensor_digest(inputs):
    h = hashlib.sha256()
    for name, tensor in sorted(inputs.items()):
        h.update(digest([name, list(tensor.shape), str(tensor.dtype)]).encode())
        # Transfer/hash in bounded chunks; works without dtype-specific numpy support.
        import torch
        flat = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
        for offset in range(0, flat.numel(), 1 << 22):
            h.update(flat[offset:offset + (1 << 22)].cpu().numpy().tobytes())
    return h.hexdigest()


def prepare(manifest, arm, *, copies=1, rotation_bytes=4 << 30):
    c, a = manifest["case"], manifest["arms"][arm]
    provider = a["provider"]
    repeat = 2 if provider.endswith("_twice") else 1
    provider = provider.removesuffix("_twice")
    gdn_adapter.ensure_paths(c, provider=provider)      # the pinned FLA checkout, before the provider modules are imported
    leaves.ensure_paths(c)      # the pinned FLA checkout, for the gated-norm family
    try:
        modules = [importlib.import_module(name) for name in provider_modules(provider, c)]
    except ModuleNotFoundError as exc:
        raise Unsupported(f"provider dependency unavailable: {exc.name}") from exc
    module = modules[0]
    for mod in modules:
        if str(Path(mod.__file__).resolve()) not in a["files"]:
            raise ValueError(f"executed provider is not pinned in arms.{arm}.files: {Path(mod.__file__).resolve()}")
    source = str(Path(module.__file__).resolve())
    family_prepare = registry.hook(registry.entry(c["family"], c.get("model")), "prepare")
    if family_prepare is None:
        raise ValueError(f"no prepare hook registered for {c['family']}/{c.get('model')}")
    return family_prepare(manifest, arm, provider=provider, repeat=repeat, modules=modules, source=source,
                          copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared)
