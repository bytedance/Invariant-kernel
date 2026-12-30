# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Fresh-process CUDA worker and bounded CPU comparison; not an admission gate."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

from ._input_cache import compare_tensor_sequences, fast_output_digest
from .adapters import Unsupported, prepare, tensor_digest
from .contract import digest, fidelity_thresholds, sha256, validate_manifest, validate_record, verify_files, write_json
from .measurement import measure
from .runner import expected_outputs, graph_exact_required
from .stats import checked_difference_samples, checked_samples


def compare_outputs(left, right, thresholds, *, per_output=None, declared=None):
    """per_output: one {mae, cosine} per output. declared: (left, right) output contracts; each
    tensor must match its own declared shape/dtype, and metrics are computed after an exact upcast (FP32 or wider) when dtypes differ."""
    import torch
    # mmap prevents two full long-context populations from being copied into RAM.
    a = torch.load(left, map_location="cpu", weights_only=True, mmap=True)
    b = torch.load(right, map_location="cpu", weights_only=True, mmap=True)
    return compare_tensor_sequences(a, b, thresholds, per_output=per_output, declared=declared)


def foreign_compute_apps(torch):
    """PIDs of other processes with a CUDA context on this process's device."""
    import subprocess
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    try:
        lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                         "--format=csv,noheader"], text=True, timeout=30).splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        return {"unavailable": repr(exc)}
    own = os.getpid()
    return sorted(int(pid) for u, pid in (line.split(",") for line in lines if line.strip())
                  if u.strip().removeprefix("GPU-") == uuid.removeprefix("GPU-") and int(pid) != own)


class GpuContended(RuntimeError):
    pass


def rotation(m):
    t = m["measurement"]
    # Hot reuses one input unless the manifest asks for rotation (MoE decode: weights must not be re-hit).
    copies = t.get("input_copies", 1 if t["cache_policy"] == "hot" else 16)
    return {"copies": copies, "rotation_bytes": t.get("rotation_bytes", 4 << 30)}


def runtime_receipt(torch):
    versions = {}
    for distribution in ("torch", "triton", "nvidia-cutlass-dsl", "flash-attn", "liger-kernel", "sonic-moe", "quack-kernels",
                         "deep-gemm", "nvidia-cublas", "nvidia-cublas-cu12", "flash-linear-attention", "fla-core",
                         "flash-attn-4", "flashinfer-python", "apache-tvm-ffi", "tilelang", "flash-qla",
                         "nvidia-cudnn-frontend", "nvidia-cudnn-cu13", "vllm"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return {"python": sys.executable, "python_version": sys.version,
            "torch_path": str(Path(torch.__file__).resolve()),
            "torch_sha256": sha256(torch.__file__), "versions": versions,
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cache_environment": {k: os.environ.get(k) for k in
                                  ("TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
                                   "CUTE_DSL_CACHE_DIR", "QUACK_CACHE_DIR", "QUACK_CACHE_AUTOTUNING", "DG_JIT_CACHE_DIR",
                                   "FLASHINFER_WORKSPACE_BASE", "XDG_CACHE_HOME",
                                   "TILELANG_CACHE_DIR", "TILELANG_TMP_DIR", "TVM_CACHE_DIR")},
            "golden_runtime_verified": False,
            "coverage": "explicitly pinned files plus loaded source inventory; not wheel/ABI qualification"}


def imported_sources(round0_cache=None, *, return_stats=False):
    """Inventory imported tracked/runtime sources; when `round0_cache` is supplied (rounds 1..N),
    verify `(size, mtime_ns)` against Round 0 and only re-hash files that are new or modified."""
    roots = {"invariant_kernel", "tools", "torch", "triton", "flash_attn", "cutlass", "liger_kernel", "sonicmoe", "quack", "deep_gemm", "fla", "flashinfer", "tilelang", "flash_qla", "cudnn", "vllm"}
    paths = {str(Path(m.__file__).resolve()) for name, m in list(sys.modules.items())
             if name.split(".")[0] in roots and getattr(m, "__file__", None)
             and Path(m.__file__).is_file()}
    hashes, stats = {}, {}
    for p in sorted(paths):
        st = os.stat(p)
        sig = [int(st.st_size), int(st.st_mtime_ns)]
        stats[p] = sig
        cached = round0_cache.get(p) if round0_cache else None
        if cached is not None and cached.get("stat") == sig and isinstance(cached.get("sha256"), str):
            hashes[p] = cached["sha256"]
        else:
            hashes[p] = sha256(p)
    return (hashes, stats) if return_stats else hashes


def run_worker(manifest_path, arm, round_index, output_path, *, probe=False, artifact_dir=None,
               stream_fidelity=False, compare_against=None, compare_digest=None, fidelity_output=None,
               round0_sources=None):
    m = validate_manifest(json.loads(Path(manifest_path).read_text()))
    out = Path(output_path)
    r = {"schema_version": 1, "manifest_sha256": digest(m), "arm": arm,
         "round": round_index, "status": "running", "stage": "source_pins", "pid": os.getpid(),
         "case": m["case"], "comparison": m["comparison"], "cache_policy": m["measurement"]["cache_policy"],
         "gate1": "not_run", "gate2": "not_run", "scope": "kernel diagnostic only"}
    started = time.monotonic()
    write_json(out, r)
    try:
        harness_files = sorted(Path(__file__).parent.glob("*.py")) + sorted(Path(__file__).parent.glob("*.json"))
        r["harness_sources"] = {str(p.resolve()): sha256(p) for p in harness_files}
        pins = m["arms"][arm]["files"]
        r["verified_files"] = verify_files(pins)
        r["stage"] = "device_and_provider"
        write_json(out, r)
        import torch
        if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) not in ((10, 0), (10, 3)):
            raise Unsupported("this pilot requires an available Blackwell SM100/SM103 device")
        r["runtime"] = runtime_receipt(torch)
        torch.set_num_threads(min(16, os.cpu_count() or 16))
        pre_prepare_allocated = int(torch.cuda.memory_allocated())
        prepared = prepare(m, arm, **rotation(m))
        torch.set_num_threads(1)
        r.update(route=prepared.route, input_sha256=prepared.input_digest,
                 provider_file=prepared.provider_file, stage="shape_probe")
        write_json(out, r)
        with torch.inference_mode():
            outputs = prepared.run()
        torch.cuda.synchronize()
        output_bytes = sum(o.numel() * o.element_size() for o in outputs)
        r["output_bytes"] = output_bytes
        # The output budget limits only what is written to disk for fidelity. It
        # never prevents timing: an over-budget shape is measured and its
        # validation is reported as partial by the controller.
        r["output_within_budget"] = output_bytes <= m["max_output_bytes"]
        r["output_contract"] = [{"shape": list(o.shape), "dtype": str(o.dtype)} for o in outputs]
        del outputs
        if probe:
            r.update(status="supported", stage="shape_probe_complete",
                     support_scope="exact shape eager execution only; graph/fidelity/performance not tested")
        else:
            r["stage"] = "graph_validation_and_measurement"
            r["foreign_compute_apps_before"] = foreign_compute_apps(torch)
            write_json(out, r)
            if r["foreign_compute_apps_before"]:
                raise GpuContended(f"other compute processes on this GPU: {r['foreign_compute_apps_before']}")
            exact_all = (arm == "candidate") and graph_exact_required(m["case"])
            measurement, outputs = measure(
                prepared,
                m["measurement"],
                require_exact=exact_all,
                pre_prepare_allocated=pre_prepare_allocated,
                collect_route=(round_index == 0),
            )
            r["foreign_compute_apps_after"] = foreign_compute_apps(torch)
            if r["foreign_compute_apps_after"]:
                raise GpuContended(f"other compute processes appeared during timing: {r['foreign_compute_apps_after']}")
            if m["measurement"].get("invocations_per_sample") == "auto":
                resolved_k = measurement["invocations_per_sample"]
                m_resolved = {**m, "measurement": {**m["measurement"], "invocations_per_sample": resolved_k}}
                r["manifest_sha256"] = digest(m_resolved)
            if arm == "candidate" and not exact_all and m["case"].get("mode") == "F+B":
                fwd_check = measurement["changed_input_graph"][0]
                if not (fwd_check.get("exact") and fwd_check.get("equal") == fwd_check.get("total")):
                    raise RuntimeError(f"changed-input forward Graph mismatch in F+B: {fwd_check}")
            checked_difference_samples(measurement["samples_ms"])
            r.update(measurement=measurement, stage="save_outputs")
            r["output_digest"] = fast_output_digest(outputs)
            if round_index == 0 and r["output_within_budget"]:
                # Full-population fidelity runs once per cell on round 0; later
                # rounds are tied to it by output digest.
                directory = Path(artifact_dir) if artifact_dir else out.parent
                directory.mkdir(parents=True, exist_ok=True)
                if compare_against and fidelity_output:
                    # Streaming GPU-accelerated round-0 fidelity against Arm 0's mmap'd artifact:
                    # avoids writing Arm 1's multi-GiB .pt on pass and skips the --compare subprocess.
                    left_tensors = torch.load(compare_against, map_location="cpu", weights_only=True, mmap=True)
                    case, arms = m["case"], m["arms"]
                    declared = [
                        [{"shape": o["shape"], "dtype": o["dtype"]} for o in expected_outputs(case, arms[a_name]["provider"])]
                        for a_name in ("candidate", "baseline")
                    ]
                    fidelity = compare_tensor_sequences(
                        left_tensors,
                        outputs,
                        m["fidelity"],
                        per_output=fidelity_thresholds(case, m["fidelity"]),
                        declared=declared,
                        expected_left_digest=compare_digest,
                    )
                    del left_tensors
                    fid_path = Path(fidelity_output)
                    write_json(fid_path, fidelity)
                    r.update(fidelity_path=str(fid_path.resolve()), output_validation="inline_fidelity")
                    if not fidelity["passed"]:
                        artifact = directory / out.with_suffix(".pt").name
                        torch.save(tuple(o.detach().cpu().contiguous() for o in outputs), artifact)
                        r["output_path"] = str(artifact.resolve())
                elif stream_fidelity:
                    artifact = directory / out.with_suffix(".pt").name
                    torch.save(tuple(o.detach().cpu().contiguous() for o in outputs), artifact)
                    r.update(output_path=str(artifact.resolve()), output_validation="streamed_for_fidelity")
                else:
                    artifact = directory / out.with_suffix(".pt").name
                    torch.save(tuple(o.detach().cpu().contiguous() for o in outputs), artifact)
                    r.update(output_path=str(artifact.resolve()), output_sha256=sha256(artifact),
                             output_validation="saved_for_fidelity")
            else:
                r["output_validation"] = "digest_only" if round_index else "output_budget_exceeded"
            r["status"] = "measured"
        r0_cache = None
        if round_index > 0 and round0_sources and Path(round0_sources).is_file():
            try:
                all_r0 = json.loads(Path(round0_sources).read_text())
                r0_cache = all_r0.get(arm)
            except (OSError, ValueError):
                r0_cache = None
        loaded_hashes, loaded_stats = imported_sources(r0_cache, return_stats=True)
        r["loaded_sources"] = loaded_hashes
        if round_index == 0:
            r["loaded_source_stats"] = loaded_stats
        verify_files(pins)
        verify_files(r["harness_sources"])
        r["stage"] = "complete"
    except (Unsupported, NotImplementedError) as exc:
        r.update(status="unsupported", error=str(exc))
    except GpuContended as exc:
        r.update(status="gpu_contended", error=str(exc))
    except Exception as exc:
        r.update(status="oom" if type(exc).__name__ == "OutOfMemoryError" else "failed",
                 error=str(exc), traceback=traceback.format_exc())
    finally:
        r["wall_s"] = time.monotonic() - started
        validate_record(r)
        write_json(out, r)
    return r


def calibrate_worker(manifest_path, arm, output_path):
    """Pilot one-invocation timings so the controller can pick a common K."""
    m = validate_manifest(json.loads(Path(manifest_path).read_text()))
    r = {"arm": arm, "status": "running", "manifest_sha256": digest(m), "pid": os.getpid()}
    try:
        verify_files(m["arms"][arm]["files"])
        import torch
        if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) not in ((10, 0), (10, 3)):
            raise Unsupported("this pilot requires an available Blackwell SM100/SM103 device")
        torch.set_num_threads(min(16, os.cpu_count() or 16))
        prepared = prepare(m, arm, **rotation(m))
        torch.set_num_threads(1)
        pilot = measure(prepared, m["measurement"], pilot_only=True)
        checked_samples(pilot["pilot_ms"])
        r.update(status="calibrated", pilot_ms=pilot["pilot_ms"], cache=pilot["cache"])
    except (Unsupported, NotImplementedError) as exc:
        r.update(status="unsupported", error=str(exc))
    except Exception as exc:
        r.update(status="oom" if type(exc).__name__ == "OutOfMemoryError" else "failed",
                 error=str(exc), traceback=traceback.format_exc())
    write_json(output_path, r)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--arm", choices=("candidate", "baseline"))
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--compare", nargs=2)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--artifact-dir")
    p.add_argument("--stream-fidelity", action="store_true")
    p.add_argument("--compare-against")
    p.add_argument("--compare-digest")
    p.add_argument("--fidelity-output")
    p.add_argument("--round0-sources")
    a = p.parse_args()
    if a.calibrate:
        if a.arm is None:
            p.error("--arm is required for calibration")
        if calibrate_worker(a.manifest, a.arm, a.output)["status"] != "calibrated":
            raise SystemExit(1)
    elif a.compare:
        manifest = json.loads(Path(a.manifest).read_text())
        case, arms = manifest["case"], manifest["arms"]
        write_json(a.output, compare_outputs(
            *a.compare, manifest["fidelity"], per_output=fidelity_thresholds(case, manifest["fidelity"]),
            declared=[[{"shape": o["shape"], "dtype": o["dtype"]} for o in expected_outputs(case, arms[arm]["provider"])]
                      for arm in ("candidate", "baseline")]))
    else:
        if a.arm is None:
            p.error("--arm is required for measurement")
        result = run_worker(a.manifest, a.arm, a.round, a.output, probe=a.probe,
                            artifact_dir=a.artifact_dir, stream_fidelity=a.stream_fidelity,
                            compare_against=a.compare_against, compare_digest=a.compare_digest,
                            fidelity_output=a.fidelity_output, round0_sources=a.round0_sources)
        if result["status"] not in ("measured", "supported"):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
