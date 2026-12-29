# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared pure-Python/lazy-CUDA helpers for repository CLI tools."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit


def find_repo_root(start: Path | str | None = None) -> Path:
    """Return the repository root containing ``pyproject.toml``."""
    anchor = Path(__file__).resolve() if start is None else Path(start).resolve()
    if anchor.is_file():
        anchor = anchor.parent
    for candidate in (anchor, *anchor.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path(__file__).resolve().parents[1]


def ensure_repo_on_sys_path(
    start: Path | str | None = None,
    *,
    include_src: bool = False,
) -> Path:
    """Ensure the repository root (and optionally ``src/``) is on ``sys.path``."""
    root = find_repo_root(start)
    for entry in (root / "src", root) if include_src else (root,):
        entry_str = str(entry)
        if entry_str not in sys.path:
            sys.path.insert(0, entry_str)
    return root


def prepend_repo_pythonpath(
    env: MutableMapping[str, str],
    repo_root: Path | str,
    *,
    include_src: bool = True,
) -> str:
    """Prepend ``repo_root/src`` then ``repo_root`` to ``env['PYTHONPATH']``, deduplicating entries."""
    root = Path(repo_root).resolve()
    desired = [str(root / "src"), str(root)] if include_src else [str(root)]
    existing_raw = str(env.get("PYTHONPATH") or "")
    existing = [entry for entry in existing_raw.split(os.pathsep) if entry]
    combined: list[str] = []
    seen: set[str] = set()
    for entry in [*desired, *existing]:
        if entry not in seen:
            seen.add(entry)
            combined.append(entry)
    value = os.pathsep.join(combined)
    env["PYTHONPATH"] = value
    return value


def assert_package_from_repo(
    repo_root: Path | str,
    *,
    package: str = "invariant_kernel",
) -> Path:
    """Verify ``package`` resolves inside ``repo_root`` rather than a foreign editable ``.pth`` or namespace shadow."""
    expected_root = Path(repo_root).resolve()
    expected_src_init = expected_root / "src" / package / "__init__.py"
    mod = sys.modules.get(package)
    pkg_file: str | None = getattr(mod, "__file__", None) if mod is not None else None
    is_namespace = False
    if pkg_file is None and mod is not None:
        locs = getattr(mod, "__path__", None)
        if locs:
            pkg_file = next(iter(locs), None)
            is_namespace = True
    if pkg_file is None:
        spec = importlib.util.find_spec(package)
        if spec is None:
            raise RuntimeError(
                f"Cannot locate package {package!r}; expected it under {expected_root}."
            )
        pkg_file = spec.origin
        if (not pkg_file or pkg_file == "namespace") and spec.submodule_search_locations:
            pkg_file = next(iter(spec.submodule_search_locations), None)
            is_namespace = True
    if not pkg_file:
        raise RuntimeError(
            f"Package {package!r} has no resolvable filesystem path; expected under {expected_root}."
        )
    resolved = Path(pkg_file).resolve()
    if is_namespace and expected_src_init.is_file() and not resolved.is_relative_to(expected_root / "src"):
        raise RuntimeError(
            f"Package {package!r} was shadowed by namespace directory {resolved} instead of "
            f"{expected_src_init} (likely created at repo root by FileLogger without "
            f"VERL_FILE_LOGGER_ROOT). Remove {resolved} and prepend "
            f"PYTHONPATH={expected_root / 'src'}{os.pathsep}{expected_root}."
        )
    if not resolved.is_relative_to(expected_root):
        raise RuntimeError(
            f"Package {package!r} resolved to {resolved} outside active repo {expected_root} "
            f"(likely shadowed by an editable .pth). Prepend "
            f"PYTHONPATH={expected_root / 'src'}{os.pathsep}{expected_root}."
        )
    return resolved


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, *, chunk_size: int = 1 << 20) -> str:
    """Stream and return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path | str, *, chunk_size: int = 8 << 20) -> str:
    """Return the Git blob SHA-1 digest of ``path``."""
    file_path = Path(path)
    size = file_path.stat().st_size
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode("ascii"))
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def i64le_sha256(values: Iterable[int]) -> str:
    """Return the SHA-256 digest of integer IDs packed as little-endian int64."""
    items = [int(value) for value in values]
    payload = struct.pack(f"<{len(items)}q", *items) if items else b""
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path | str) -> Any:
    """Read and parse UTF-8 JSON from ``path``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = False,
    allow_nan: bool = True,
) -> Path:
    """Atomically write ``payload`` as UTF-8 JSON to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(
            payload,
            indent=indent,
            sort_keys=sort_keys,
            allow_nan=allow_nan,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


def load_tool_module(module_name: str, path: Path | str) -> Any:
    """Load and execute a repository tool script by file path."""
    tool_path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(module_name, tool_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load tool module from {tool_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def require_cuda(
    *,
    capability: tuple[int, int] | None = None,
    min_devices: int = 1,
    message: str | None = None,
) -> tuple[int, int]:
    """Fail closed unless CUDA (and optional compute capability) is available."""
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < min_devices:
        raise RuntimeError(message or "requires an available CUDA GPU")
    observed = tuple(int(part) for part in torch.cuda.get_device_capability())
    if capability is not None and observed != capability:
        raise RuntimeError(
            message or f"requires CUDA capability {capability}, found {observed}"
        )
    return (observed[0], observed[1])


def require_sm100(
    message: str = "requires a Blackwell SM100/SM103 (B200/GB300) CUDA device",
) -> tuple[int, int]:
    """Fail closed unless a Blackwell SM100/SM103 CUDA device is active."""
    observed = require_cuda(capability=None, message=message)
    if observed not in ((10, 0), (10, 3)):
        raise RuntimeError(
            f"{message} (found CUDA capability {observed})"
        )
    return observed


def tensor_sha256(tensor: Any) -> str:
    """Return the raw-byte SHA-256 digest of a PyTorch tensor."""
    import torch

    raw = tensor.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


_STANDARD_NCCL_LIB_DIRS: tuple[str, ...] = (
    "/usr/local/gib/lib64",
    "/usr/local/lib",
    "/usr/local/lib64",
    "/usr/lib",
    "/usr/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/lib/aarch64-linux-gnu",
)
_ALLOC_CONF_KEYS: tuple[str, ...] = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
_TRUTHY_ALLOC_VALUES: frozenset[str] = frozenset({"true", "1", "yes", "on"})
_TRACEBACK_HEADER = "Traceback (most recent call last):"
_CHAINED_EXC_MARKERS: tuple[str, ...] = (
    "During handling of the above exception, another exception occurred:",
    "The above exception was the direct cause of the following exception:",
)
_WRAPPER_TRACEBACK_MARKERS: tuple[str, ...] = (
    "Engine core initialization failed",
    "See root cause above",
    "ChildFailedError",
)
_LOG_BOUNDARY_RE = re.compile(
    r"^(?:\[(?:INFO|WARNING|WARN|ERROR|DEBUG|CRITICAL|[IWEF]\d{4})\b|"
    r"(?:INFO|WARNING|WARN|ERROR|DEBUG|CRITICAL)\s+\d{2}-\d{2}\b|"
    r"[IWEF]\d{4}\s+\d{2}:\d{2}:|"
    r"===\s*(?:STDOUT|STDERR)\s*===|"
    r"\([A-Za-z0-9_.-]+\s+pid=\d+\)|"
    r"\[rank\d+\]:)"
)


def _has_nccl_net_plugin(env: Mapping[str, str]) -> bool:
    """Return True if an external ``libnccl-net*.so*`` plugin exists in library paths."""
    plugin_spec = env.get("NCCL_NET_PLUGIN", "").strip()
    if plugin_spec and plugin_spec.lower() not in {"none", "auto"}:
        plugin_path = Path(plugin_spec)
        if plugin_path.is_file():
            return True

    search_dirs: list[str] = []
    raw_ld = env.get("LD_LIBRARY_PATH", "")
    if raw_ld:
        search_dirs.extend(p for p in raw_ld.split(os.pathsep) if p)
    search_dirs.extend(_STANDARD_NCCL_LIB_DIRS)

    seen: set[str] = set()
    for raw_dir in search_dirs:
        if raw_dir in seen:
            continue
        seen.add(raw_dir)
        lib_dir = Path(raw_dir)
        if not lib_dir.is_dir():
            continue
        try:
            for candidate in lib_dir.glob("libnccl-net*.so*"):
                if candidate.is_file():
                    return True
        except OSError:
            continue
    return False


def _strip_expandable_segments_true(raw_conf: str) -> str:
    """Remove ``expandable_segments:True`` entries from a PyTorch allocator config string."""
    kept: list[str] = []
    for part in raw_conf.split(","):
        token = part.strip()
        if not token:
            continue
        key, sep, value = token.partition(":")
        if (
            sep
            and key.strip().lower() == "expandable_segments"
            and value.strip().lower() in _TRUTHY_ALLOC_VALUES
        ):
            continue
        kept.append(token)
    return ",".join(kept)


def sanitize_single_node_nccl_and_alloc_env(
    env: MutableMapping[str, str],
    *,
    nnodes: int = 1,
) -> MutableMapping[str, str]:
    """Sanitize container NCCL and PyTorch allocator env vars for standalone GPU launchers.

    Mutates ``env`` in place and returns it:
    1. Drops ``NCCL_TUNER_CONFIG_PATH`` if empty or pointing to a missing file.
    2. When ``nnodes == 1`` and ``NCCL_NET`` is ``gIB`` (case-insensitive) without an
       installed ``libnccl-net*.so*`` plugin on disk, unsets ``NCCL_NET`` so single-node
       NCCL initializes cleanly without dlopen failure.
    3. Strips ``expandable_segments:True`` from ``PYTORCH_CUDA_ALLOC_CONF`` and
       ``PYTORCH_ALLOC_CONF`` to prevent B200 HBM-ceiling virtual-segment stall regressions.
    """
    tuner_path = env.get("NCCL_TUNER_CONFIG_PATH")
    if tuner_path is not None:
        stripped_tuner = tuner_path.strip()
        if not stripped_tuner or not Path(stripped_tuner).is_file():
            env.pop("NCCL_TUNER_CONFIG_PATH", None)

    if int(nnodes) == 1:
        nccl_net = env.get("NCCL_NET", "").strip().lower()
        if nccl_net == "gib" and not _has_nccl_net_plugin(env):
            env.pop("NCCL_NET", None)

    for key in _ALLOC_CONF_KEYS:
        raw_val = env.get(key)
        if raw_val is None:
            continue
        cleaned = _strip_expandable_segments_true(raw_val)
        if cleaned:
            env[key] = cleaned
        else:
            env.pop(key, None)

    return env


def _discover_active_rdma_hcas(ib_root: Path | None = None) -> list[str]:
    """Return sorted active RDMA HCA names (e.g. ``['mlx5_0', ..., 'mlx5_7']``) from sysfs."""
    root = Path("/sys/class/infiniband") if ib_root is None else Path(ib_root)
    if not root.is_dir():
        return []
    found: list[tuple[str, int, str]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        state_file = entry / "ports" / "1" / "state"
        try:
            state_txt = state_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "ACTIVE" not in state_txt.upper():
            continue
        m = re.match(r"^(.*?)(\d+)$", entry.name)
        prefix = m.group(1) if m else entry.name
        idx = int(m.group(2)) if m else 0
        found.append((prefix, idx, entry.name))
    found.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[2] for item in found]


def _count_physical_nvidia_gpus(dev_root: Path = Path("/dev")) -> int | None:
    """Return physical NVIDIA GPU device count on this host, or ``None`` if unavailable."""
    try:
        devs = [p.name for p in dev_root.iterdir() if re.fullmatch(r"nvidia\d+", p.name)]
        if devs:
            return len(devs)
    except OSError:
        pass
    return None


def pin_local_rank_ib_hca(
    env: MutableMapping[str, str],
    *,
    local_rank: int,
    local_world_size: int,
    nnodes: int = 1,
    ep_size: int = 1,
    ib_root: Path | None = None,
    min_nchannels: int | None = None,
    ib_qps_per_connection: int | None = None,
    nccl_proto: str | None = None,
    total_physical_gpus: int | None = None,
) -> str | None:
    """Bind each local GPU rank to its own active RDMA HCA(s) under multi-node EP.

    Supports both 1:1 hosts (e.g. 8xB200 with 8 HCAs) and N:1 multi-NIC-per-GPU
    hosts (e.g. 4xGB300 with 8 HCAs -> 2 HCAs/GPU). N:1 slicing only activates
    when ``local_world_size`` matches the full physical host GPU count so a
    partial-node slice (e.g. 4 GPUs on an 8-GPU host) never over-allocates
    neighboring GPUs' HCAs.
    """
    if int(nnodes) <= 1 or int(ep_size) <= 1 or int(local_world_size) <= 1:
        return None
    if str(env.get("NCCL_IB_DISABLE", "0")).strip() == "1":
        return None

    cur_hca = str(env.get("NCCL_IB_HCA", "")).strip()
    if cur_hca.startswith("^"):
        return None

    phys_idx = int(local_rank)
    vis_raw = str(env.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if vis_raw:
        vis_parts = [p.strip() for p in vis_raw.split(",") if p.strip()]
        if 0 <= int(local_rank) < len(vis_parts) and vis_parts[int(local_rank)].isdigit():
            phys_idx = int(vis_parts[int(local_rank)])

    phys_gpu_cnt = (
        int(total_physical_gpus)
        if total_physical_gpus is not None
        else _count_physical_nvidia_gpus()
    )

    def _select_hca_slice(hcas: Sequence[str], exact_prefix: str) -> str | None:
        n_hca = len(hcas)
        lws = int(local_world_size)
        if n_hca == lws and 0 <= phys_idx < n_hca:
            return f"{exact_prefix}{hcas[phys_idx]}"
        if (
            n_hca > lws
            and n_hca % lws == 0
            and phys_gpu_cnt is not None
            and phys_gpu_cnt == lws
            and 0 <= phys_idx < lws
        ):
            stride = n_hca // lws
            lo = phys_idx * stride
            return f"{exact_prefix}{','.join(hcas[lo : lo + stride])}"
        return None

    chosen: str | None = None
    if "," in cur_hca:
        exact_prefix = "=" if cur_hca.startswith("=") else ""
        hca_list = [p.strip() for p in cur_hca.lstrip("=").split(",") if p.strip()]
        chosen = _select_hca_slice(hca_list, exact_prefix)
        if chosen is None:
            return None
    else:
        stripped = cur_hca.lstrip("=")
        # Respect explicit single-device pins (e.g. "mlx5_3" or "mlx5_3:1").
        if stripped and (re.search(r"_\d+$", stripped) or ":" in stripped):
            return None
        active_hcas = _discover_active_rdma_hcas(ib_root=ib_root)
        if stripped:
            active_hcas = [h for h in active_hcas if h.startswith(stripped)]
        chosen = _select_hca_slice(active_hcas, "")
        if chosen is None:
            return None

    env["NCCL_IB_HCA"] = chosen
    if min_nchannels is not None:
        env["NCCL_MIN_NCHANNELS"] = str(int(min_nchannels))
    else:
        env.setdefault("NCCL_MIN_NCHANNELS", "8")
    if ib_qps_per_connection is not None:
        env["NCCL_IB_QPS_PER_CONNECTION"] = str(int(ib_qps_per_connection))
    else:
        env.setdefault("NCCL_IB_QPS_PER_CONNECTION", "8")
    if nccl_proto is not None:
        env["NCCL_PROTO"] = str(nccl_proto)
    return chosen


def _coerce_text(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _strip_worker_prefix(line: str, norm_prefix: str) -> str | None:
    if not norm_prefix:
        return line
    if not line.startswith(norm_prefix):
        return None
    rest = line[len(norm_prefix) :]
    if rest.startswith(" "):
        rest = rest[1:]
    return rest


def _extract_traceback_blocks(text: str) -> list[str]:
    """Extract all complete ``Traceback (most recent call last):`` blocks (including prefixed lines)."""
    lines = text.splitlines()
    blocks: list[str] = []
    consumed_headers: set[int] = set()

    for start_idx, line in enumerate(lines):
        if start_idx in consumed_headers:
            continue
        hdr_pos = line.find(_TRACEBACK_HEADER)
        if hdr_pos < 0:
            continue
        raw_prefix = line[:hdr_pos]
        norm_prefix = raw_prefix.rstrip(" ")

        collected = [line]
        seen_frame_or_body = False
        seen_exception = False
        idx = start_idx + 1
        while idx < len(lines):
            cur = lines[idx]
            body = _strip_worker_prefix(cur, norm_prefix)
            if body is None:
                # Interleaved line from a different worker/rank prefix: skip without terminating.
                idx += 1
                continue

            if body.startswith(_TRACEBACK_HEADER):
                if seen_exception and any(
                    marker in collected[-1] for marker in _CHAINED_EXC_MARKERS
                ):
                    consumed_headers.add(idx)
                    collected.append(cur)
                    seen_exception = False
                    seen_frame_or_body = False
                    idx += 1
                    continue
                break

            if any(body.startswith(marker) for marker in _CHAINED_EXC_MARKERS):
                collected.append(cur)
                idx += 1
                continue

            if not seen_exception:
                if not body.strip():
                    collected.append(cur)
                    idx += 1
                    continue
                if body.startswith((" ", "\t")) or body.startswith("[Previous line repeated"):
                    seen_frame_or_body = True
                    collected.append(cur)
                    idx += 1
                    continue
                # First non-indented line after frames is the exception type/message.
                if _LOG_BOUNDARY_RE.match(body):
                    break
                collected.append(cur)
                seen_exception = True
                idx += 1
                continue

            # After the exception line, include chained markers or multi-line exception details.
            if not body.strip():
                # Peek ahead for a chained exception marker for the same worker prefix.
                look = idx + 1
                found_chain = False
                while look < len(lines):
                    nxt_body = _strip_worker_prefix(lines[look], norm_prefix)
                    if nxt_body is None:
                        look += 1
                        continue
                    found_chain = any(
                        nxt_body.startswith(marker) for marker in _CHAINED_EXC_MARKERS
                    )
                    break
                if found_chain:
                    collected.append(cur)
                    idx += 1
                    continue
                break

            if _LOG_BOUNDARY_RE.match(body):
                break
            if not norm_prefix and _LOG_BOUNDARY_RE.match(cur):
                break
            # Stop on common non-exception launcher summary lines.
            if body.startswith(("W", "E", "I")) and len(body) > 5 and body[1:5].isdigit():
                break
            if not seen_frame_or_body:
                break
            collected.append(cur)
            idx += 1

        while collected and not collected[-1].strip():
            collected.pop()
        if collected:
            blocks.append("\n".join(collected))

    return blocks


def extract_subprocess_error(
    stderr: str | bytes | None,
    stdout: str | bytes | None = None,
    *,
    log_path: Path | str | None = None,
    max_chars: int = 8000,
) -> str:
    """Persist full subprocess output to a sibling ``.stderr.log`` and extract the full traceback.

    When ``log_path`` is provided, writes the complete combined output to
    ``<log_path>.stderr.log`` (reusing ``log_path`` directly if it already ends with
    ``.stderr.log``). Extracts the last complete ``Traceback (most recent call last):``
    block (and preserves an immediately preceding root-cause traceback when the final
    traceback is a parent wrapper such as vLLM's ``Engine core initialization failed``
    or torchrun's ``ChildFailedError``).
    """
    err_text = _coerce_text(stderr)
    out_text = _coerce_text(stdout)

    sections: list[str] = []
    if err_text.strip():
        sections.append(f"=== STDERR ===\n{err_text}" if out_text.strip() else err_text)
    if out_text.strip():
        sections.append(f"=== STDOUT ===\n{out_text}" if err_text.strip() else out_text)
    combined = "\n\n".join(sections)

    written_log: Path | None = None
    if log_path is not None:
        raw_log = Path(log_path)
        written_log = (
            raw_log
            if raw_log.name.endswith(".stderr.log")
            else raw_log.with_suffix(".stderr.log")
        )
        written_log.parent.mkdir(parents=True, exist_ok=True)
        written_log.write_text(
            combined if combined.endswith("\n") else (combined + "\n"),
            encoding="utf-8",
        )

    blocks = _extract_traceback_blocks(err_text) or _extract_traceback_blocks(out_text)
    if blocks:
        selected = blocks[-1]
        if len(blocks) >= 2 and any(m in selected for m in _WRAPPER_TRACEBACK_MARKERS):
            # Walk backward to find the nearest non-wrapper root-cause traceback.
            for candidate in reversed(blocks[:-1]):
                if not any(m in candidate for m in _WRAPPER_TRACEBACK_MARKERS):
                    selected = f"{candidate}\n\n{selected}"
                    break
        summary = selected
    elif combined.strip():
        summary = combined.strip()
        if max_chars > 0 and len(summary) > max_chars:
            summary = summary[-max_chars:]
    else:
        summary = "subprocess exited without output"

    if written_log is not None:
        summary = f"{summary}\n[full_log: {written_log}]"
    return summary


# ---------------------------------------------------------------------------
# Shared Standalone Benchmark, Provenance & Manifest Helpers
# ---------------------------------------------------------------------------

VALID_MODEL_PROFILES: tuple[str, ...] = (
    "qwen35",
    "gemma4",
    "qwen38",
    "qwen4_35b",
    "glm5",
    "inkling2",
    "deepseek_v41",
)


def resolve_model_profile(model: str | None, requested_profile: str) -> str:
    """Resolve explicit or model-path-inferred profile (defaulting to ``qwen35``)."""
    if requested_profile != "auto":
        if requested_profile not in VALID_MODEL_PROFILES:
            raise ValueError(
                f"--model-profile must be 'auto' or one of {VALID_MODEL_PROFILES}, "
                f"got {requested_profile!r}"
            )
        return requested_profile
    lowered = (model or "").strip().lower()
    if any(tok in lowered for tok in ("deepseek_v41", "deepseek-v4.1", "deepseek-v41", "dsv41")):
        return "deepseek_v41"
    if any(tok in lowered for tok in ("glm5", "glm-5", "glm_5", "glm_moe_dsa")):
        return "glm5"
    if any(tok in lowered for tok in ("inkling2", "inkling-2", "inkling_2")):
        return "inkling2"
    if any(tok in lowered for tok in ("gemma4", "gemma-4", "gemma_4")):
        return "gemma4"
    if any(tok in lowered for tok in ("qwen38", "qwen3.8", "qwen3_8", "qwen4_exp", "qwen4-exp")):
        return "qwen38"
    if any(tok in lowered for tok in ("qwen4_35b", "qwen4-35b", "qwen4_moe", "qwen4-moe", "qwen4")):
        return "qwen4_35b"
    if any(tok in lowered for tok in ("qwen35", "qwen3.5", "qwen3_5")):
        return "qwen35"
    return "qwen35"


def parse_int_csv(
    raw: str | Sequence[int] | None,
    *,
    name: str,
    min_value: int = 1,
    allow_duplicates: bool = False,
) -> list[int]:
    """Parse a comma-separated integer list (or int sequence) with strict validation."""
    if raw is None:
        raise ValueError(f"{name} must not be None")
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"{name} must be a non-empty comma-separated list of integers")
        parsed: list[int] = []
        for part in parts:
            try:
                val = int(part)
            except ValueError as exc:
                raise ValueError(f"{name} contains non-integer value {part!r}") from exc
            parsed.append(val)
    else:
        parsed = [int(v) for v in raw]
        if not parsed:
            raise ValueError(f"{name} must be non-empty")

    seen: set[int] = set()
    for val in parsed:
        if val < min_value:
            raise ValueError(f"{name} entries must be >= {min_value}, got {val}")
        if not allow_duplicates and val in seen:
            raise ValueError(f"{name} contains duplicate entry {val}")
        seen.add(val)
    return parsed


def parse_gpus(raw: str | None) -> list[int] | None:
    """Parse ``--gpus`` (e.g. ``'0,1,2,3'``) into validated unique non-negative GPU indices."""
    if raw is None:
        return None
    return parse_int_csv(str(raw), name="--gpus", min_value=0, allow_duplicates=False)


def apply_nvme_compile_cache(cache_root: Path) -> dict[str, str]:
    """Ensure ``cache_root`` exists and wire default NVMe compile caches."""
    cache_root = Path(cache_root).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    from tools.precompile_kernels import resolve_cache_paths

    paths = resolve_cache_paths(
        aot_dir=cache_root / "cute_aot",
        cache_root=cache_root,
        environ={},
    )
    applied: dict[str, str] = {}
    for key, val in paths.env_vars.items():
        if not os.environ.get(key):
            os.environ[key] = val
        applied[key] = os.environ[key]
    return applied


def float32_bits(value: float) -> str:
    """Encode ``float(value)`` as big-endian IEEE-754 float32 hex."""
    return struct.pack(">f", float(value)).hex()


def selected_logprob_bits(
    completion: Any,
    *,
    require_finite: bool = False,
) -> tuple[list[float], list[str]]:
    """Extract selected-token logprob floats and big-endian FP32 hex bit strings."""
    if completion.logprobs is None:
        raise RuntimeError("completion did not expose selected-token logprobs")
    values: list[float] = []
    bits: list[str] = []
    for position, (token_id, row) in enumerate(
        zip(completion.token_ids, completion.logprobs, strict=True)
    ):
        if token_id not in row:
            raise RuntimeError(
                f"selected token {token_id} is absent at decode position {position}"
            )
        value = float(row[token_id].logprob)
        if require_finite and not math.isfinite(value):
            raise RuntimeError(
                f"selected logprob is non-finite at decode position {position}"
            )
        values.append(value)
        bits.append(float32_bits(value))
    return values, bits


def distribution_record(
    name: str,
    *,
    include_direct_url: bool = True,
) -> dict[str, Any]:
    """Return distribution version (and optional parsed ``direct_url.json``)."""
    distribution = importlib.metadata.distribution(name)
    record: dict[str, Any] = {"name": name, "version": distribution.version}
    if include_direct_url:
        direct_url = distribution.read_text("direct_url.json")
        record["direct_url"] = None if direct_url is None else json.loads(direct_url)
    return record


def module_file_record(module_name: str) -> dict[str, str]:
    """Import ``module_name`` and record its resolved file path and SHA-256 digest."""
    module = importlib.import_module(module_name)
    module_file = getattr(module, "__file__", None)
    if module_file is None:
        raise RuntimeError(f"module {module_name} has no installed file")
    path = Path(module_file).resolve()
    return {"module": module_name, "path": str(path), "sha256": sha256_file(path)}


def installed_wheel_record(name: str, supplied_wheel: Path) -> dict[str, Any]:
    """Bind installed distribution ``name`` to ``supplied_wheel`` by SHA-256 bytes."""
    distribution = importlib.metadata.distribution(name)
    raw_direct_url = distribution.read_text("direct_url.json")
    if raw_direct_url is None:
        raise RuntimeError(f"{name} has no direct_url.json provenance")
    direct_url = json.loads(raw_direct_url)
    if bool(direct_url.get("dir_info", {}).get("editable", False)):
        raise RuntimeError(f"{name} is installed editable")
    parsed = urlsplit(str(direct_url.get("url", "")))
    if parsed.scheme != "file":
        raise RuntimeError(f"{name} was not installed from a local wheel")
    installed_wheel = Path(unquote(parsed.path)).resolve()
    supplied_wheel = supplied_wheel.resolve()
    if not installed_wheel.is_file() or not supplied_wheel.is_file():
        raise RuntimeError(f"{name} wheel bytes are unavailable for verification")
    installed_sha256 = sha256_file(installed_wheel)
    supplied_sha256 = sha256_file(supplied_wheel)
    if installed_sha256 != supplied_sha256:
        raise RuntimeError(
            f"installed {name} wheel does not match supplied artifact: "
            f"{installed_sha256} != {supplied_sha256}"
        )
    return {
        "name": name,
        "version": distribution.version,
        "filename": supplied_wheel.name,
        "sha256": supplied_sha256,
        "direct_url": direct_url,
    }


def verify_installed_wheel_path(
    path: Path,
    distribution_name: str,
    *,
    reject_editable: bool = True,
) -> dict[str, Any]:
    """Bind installed distribution to an exact caller-supplied ``.whl`` path."""
    path = path.resolve()
    if not path.is_file() or path.suffix != ".whl":
        raise RuntimeError(f"wheel is missing or not a .whl file: {path}")
    distribution = distribution_record(distribution_name, include_direct_url=True)
    direct_url = distribution["direct_url"]
    if not isinstance(direct_url, dict) or not direct_url.get("url"):
        raise RuntimeError(
            f"{distribution_name} has no non-editable wheel direct_url provenance"
        )
    if reject_editable and bool(direct_url.get("dir_info", {}).get("editable")):
        raise RuntimeError(f"{distribution_name} is installed editable")
    parsed = urlsplit(str(direct_url["url"]))
    installed_from = (
        Path(unquote(parsed.path)).resolve() if parsed.scheme == "file" else None
    )
    if installed_from != path:
        raise RuntimeError(
            f"{distribution_name} was installed from {direct_url['url']!r}, not {path}"
        )
    return {
        "distribution": distribution_name,
        "filename": path.name,
        "sha256": sha256_file(path),
        "installed_direct_url": direct_url,
    }


def enum_string(value: Any) -> str | None:
    """Return ``str(value.value)`` for enum-like objects, or ``None``."""
    if value is None:
        return None
    return str(getattr(value, "value", value))


def resolved_vllm_engine_config(llm: Any) -> dict[str, Any]:
    """Extract normalized vLLM engine configuration fields for profile artifacts."""
    config = llm.llm_engine.vllm_config
    model = config.model_config
    multimodal = model.multimodal_config
    scheduler = config.scheduler_config
    cache = config.cache_config
    compilation = config.compilation_config
    parallel = config.parallel_config
    return {
        "model": str(model.model),
        "dtype": str(model.dtype),
        "architectures": list(model.hf_config.architectures),
        "language_model_only": bool(multimodal.language_model_only),
        "mm_encoder_tp_mode": str(multimodal.mm_encoder_tp_mode),
        "mm_processor_cache_gb": float(multimodal.mm_processor_cache_gb),
        "tensor_parallel_size": int(parallel.tensor_parallel_size),
        "pipeline_parallel_size": int(parallel.pipeline_parallel_size),
        "distributed_executor_backend": enum_string(
            parallel.distributed_executor_backend
        ),
        "max_model_len": int(model.max_model_len),
        "max_num_seqs": int(scheduler.max_num_seqs),
        "max_num_batched_tokens": int(scheduler.max_num_batched_tokens),
        "enable_chunked_prefill": bool(scheduler.enable_chunked_prefill),
        "enable_prefix_caching": bool(cache.enable_prefix_caching),
        "gpu_memory_utilization": float(cache.gpu_memory_utilization),
        "block_size": int(cache.block_size),
        "speculative_config": None
        if config.speculative_config is None
        else str(config.speculative_config),
        "compilation_mode": enum_string(compilation.mode),
        "cudagraph_mode": enum_string(compilation.cudagraph_mode),
        "cudagraph_capture_sizes": list(compilation.cudagraph_capture_sizes or ()),
        "compilation_splitting_ops": list(compilation.splitting_ops or ()),
    }


def verify_qwen38_checkpoint_record(
    checkpoint: Path,
    report_path: Path,
    *,
    model_id: str,
    model_revision: str,
    expected_architecture: str,
    ple_layer_ids: Sequence[int] = (2,),
) -> dict[str, Any]:
    """Validate an exact Qwen3.8 checkpoint preflight report and config contract."""
    checkpoint = checkpoint.resolve()
    report_path = report_path.resolve()
    report = read_json(report_path)
    if report.get("kind") != "qwen38_exact_checkpoint_preflight" or not report.get("ok"):
        raise RuntimeError("exact checkpoint preflight report is not successful")
    model = report.get("model", {})
    if model.get("identity") != model_id or model.get("revision") != model_revision:
        raise RuntimeError("checkpoint preflight identifies a different model")
    if Path(str(model.get("local_root"))).resolve() != checkpoint:
        raise RuntimeError("checkpoint path differs from its exact preflight")
    config = read_json(checkpoint / "config.json")
    if config.get("architectures") != [expected_architecture]:
        raise RuntimeError("checkpoint does not select the multimodal architecture")
    if config.get("language_model_only") is not False:
        raise RuntimeError("checkpoint disables ViT")
    expected_ple = list(ple_layer_ids)
    if config.get("text_config", {}).get("ple_layer_ids") != expected_ple:
        raise RuntimeError("checkpoint PLE layer contract changed")
    return {
        "identity": model_id,
        "revision": model_revision,
        "path": str(checkpoint),
        "preflight_report": str(report_path),
        "preflight_report_sha256": sha256_file(report_path),
        "config_sha256": sha256_file(checkpoint / "config.json"),
        "weight_index_sha256": sha256_file(checkpoint / "model.safetensors.index.json"),
        "architecture": expected_architecture,
        "language_model_only": False,
        "ple_layer_ids": expected_ple,
    }


def load_multimodal_workload_packet(
    path: Path,
    *,
    expected_kind: str,
    expected_count: int,
    count_error: str,
    slot_error: str,
) -> tuple[dict[str, Any], Path]:
    """Load and verify a staged multimodal workload packet and its image digests."""
    resolved = path.resolve()
    packet = read_json(resolved)
    if packet.get("schema_version") != 1:
        raise RuntimeError("unsupported workload schema")
    if packet.get("kind") != expected_kind:
        raise RuntimeError("workload kind mismatch")
    requests = packet.get("requests")
    if not isinstance(requests, list) or len(requests) != expected_count:
        raise RuntimeError(count_error)
    root = resolved.parent
    for slot, request in enumerate(requests):
        if request.get("slot") != slot:
            raise RuntimeError(slot_error)
        image_record = request.get("image", {})
        image_path = (root / str(image_record.get("path"))).resolve()
        if not image_path.is_relative_to(root):
            raise RuntimeError("workload image escapes its packet directory")
        if not image_path.is_file():
            raise RuntimeError(f"workload image is missing: {image_path}")
        if image_path.stat().st_size != int(image_record.get("bytes", -1)):
            raise RuntimeError(f"workload image size changed: {image_path}")
        if sha256_file(image_path) != image_record.get("sha256"):
            raise RuntimeError(f"workload image digest changed: {image_path}")
    return packet, root


def load_vllm_dev_manifest(
    path: Path,
    *,
    error_cls: type[Exception] = RuntimeError,
) -> dict[str, Any]:
    """Load and validate a Qwen3.8 vLLM development manifest TOML."""
    if not path.is_file():
        raise error_cls(f"manifest is missing: {path}")
    manifest = tomllib.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise error_cls("unsupported manifest schema")
    if manifest.get("admission") is not False:
        raise error_cls("development manifest became admission")
    revision = str(manifest["upstream"]["revision"])
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise error_cls("upstream revision must be a full lowercase Git SHA")
    return manifest


def run_checked_command(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    capture: bool = True,
    text: bool = True,
    check: bool = True,
    echo: bool = False,
    error_cls: type[Exception] = RuntimeError,
) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess with consistent failure reporting."""
    cmd = list(command)
    if echo:
        print(f"+ {shlex.join(cmd)}", file=sys.stderr, flush=True)
    result = subprocess.run(
        cmd,
        cwd=cwd,
        env=dict(env) if env is not None else None,
        check=False,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=text,
    )
    if check and result.returncode:
        output = ""
        if capture:
            if text:
                output = f"\n{result.stdout}{result.stderr}".rstrip()
            else:
                stderr = (result.stderr or b"").decode("utf-8", errors="replace").strip()
                output = f"\n{stderr}" if stderr else ""
        raise error_cls(
            f"command failed ({result.returncode}): {shlex.join(cmd)}{output}"
        )
    return result
