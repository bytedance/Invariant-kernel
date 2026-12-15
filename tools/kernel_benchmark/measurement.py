# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Graph-difference timing: K x (reset, flush, kernel) minus K x (reset, flush).

Inner per-invocation CUDA events cost ~3 us each inside a Graph and vary by
process (A/A control 2026-11-06), so they cannot bracket us-scale kernels.
Each sample instead times two whole Graph replays with outer events; the
eviction control graph removes flush cost and its per-process mode.
"""
import ctypes
import ctypes.util
import math
import time


def timed_body(run, *, reset, flush):
    # Shared by CUDA capture and CPU order tests. Never flush once and then time
    # an inner loop: that silently turns a cold measurement into a hot one.
    reset()
    flush()
    return run()


def cache_sizes(policy, detected_l2, declared_l2=0, flush_bytes=0):
    if policy == "hot":
        return {"policy": "hot", "l2_bytes": detected_l2 or declared_l2, "flush_bytes": 0}
    if policy != "cold_l2":
        raise ValueError("unknown cache policy")
    l2 = detected_l2 or declared_l2
    if l2 <= 0 or (detected_l2 and declared_l2 and detected_l2 != declared_l2):
        raise ValueError("L2 size is unavailable or disagrees with declared size")
    size = flush_bytes or 2 * l2
    if size <= l2:
        raise ValueError("cold-L2 eviction working set must exceed device L2")
    return {"policy": policy, "l2_bytes": l2, "flush_bytes": size,
            "method": "read-only sweep before every single timed invocation",
            "l2_source": "cuda_device_attribute" if detected_l2 else "manifest_override"}


def device_l2(torch):
    size = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "l2_cache_size", 0)
    if size:
        return int(size)
    try:
        cudart = ctypes.CDLL(ctypes.util.find_library("cudart") or "libcudart.so")
        fn = cudart.cudaDeviceGetAttribute
        fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int
        value = ctypes.c_int()
        # cudaDevAttrL2CacheSize = 38, CUDA driver_types.h.
        if fn(ctypes.byref(value), 38, torch.cuda.current_device()) == 0:
            return value.value
    except (OSError, AttributeError):
        pass
    return 0


INLINE_CALIBRATE_MAX_K = 256
INLINE_CALIBRATE_TARGET_MS = 3.0


def choose_invocations(pilot_ms, target_ms, *, limit=4000):
    """Common K from the slower arm's pilot so each sample covers >= target_ms of timed work."""
    slowest = max(pilot_ms)
    if not slowest > 0:
        raise ValueError("pilot time must be positive")
    return max(1, min(limit, math.ceil(target_ms / slowest)))


def capture_body(torch, graph, stream, bodies, invocations, flush, reset, repeat=1, resets=None):
    """Capture K x (reset, flush, body); invocation i uses bodies[i % len(bodies)].

    `resets` (stateful adapters, e.g. the in-place GDN decode state): one reset per input copy, invocation i runs resets[i % len(resets)]
    in place of `reset`. The control graph gets the same resets, so they cancel in the graph difference.

    Rotating over separately allocated input copies averages physical-placement
    effects inside each process. Only the last outputs stay alive; earlier ones
    are released inside capture so the pool can reuse them.
    """
    # Keep the last len(bodies) outputs alive so freshly allocated outputs also
    # rotate across addresses instead of reusing one pool block every time.
    window = []
    with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
        for i in range(invocations * repeat):
            if len(window) >= len(bodies):
                window.pop(0)
            window.append(timed_body(bodies[i % len(bodies)], reset=resets[i % len(resets)] if resets else reset, flush=flush))
    return window[-1] if window else None


def replay_ms(torch, graph, stream):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        begin.record(stream)
        graph.replay()
        end.record(stream)
    end.synchronize()
    return float(begin.elapsed_time(end))


def difference_samples(time_full, time_control, count, invocations):
    """Alternate replay order per sample so drift does not favour either graph."""
    samples, full, control = [], [], []
    for i in range(count):
        if i % 2:
            f = time_full(); c = time_control()
        else:
            c = time_control(); f = time_full()
        full.append(f); control.append(c)
        samples.append((f - c) / invocations)
    return samples, full, control


def make_flush(torch, flush_bytes):
    """Read-only eviction: an FP32 reduction over the sweep buffer into a 0-d sink.

    A read/write sweep would leave the whole L2 dirty, so the timed kernel would
    pay those write-backs. FP32 sum runs near bandwidth (~49 us for 2 x L2 on
    B200); an int32->int64 sum took ~294 us and dominated difference noise.
    Uses a cheap deterministic non-constant FP32 pattern in [0.5, 1.5) instead of
    Box-Muller RNG (avoids host/GPU RNG cost and defeats hardware constant-line
    compression while keeping the reduction sum bounded and finite).
    """
    if not flush_bytes:
        return (lambda: None), None
    words = (flush_bytes + 3) // 4
    if hasattr(torch, "empty") and hasattr(torch, "arange") and hasattr(torch, "int64"):
        tile = min(words, 4096)
        # 4096-word deterministic non-constant tile in [0.5, 1.5), repeated via 2D view copy.
        idx = torch.arange(tile, device="cuda", dtype=torch.int64)
        pattern = (((idx * 2654435761) & 0xFFFF).to(torch.float32) * (1.0 / 65536.0)) + 0.5
        buffer = torch.empty((words,), device="cuda", dtype=torch.float32)
        if words <= tile:
            buffer.copy_(pattern[:words])
        else:
            full_tiles = words // tile
            buffer[: full_tiles * tile].view(full_tiles, tile).copy_(pattern)
            rem = words - full_tiles * tile
            if rem:
                buffer[full_tiles * tile :].copy_(pattern[:rem])
    else:
        buffer = torch.randn((words,), device="cuda", dtype=torch.float32)
    sink = torch.zeros((), device="cuda", dtype=torch.float32)
    return (lambda: torch.sum(buffer, dim=0, out=sink)), (buffer, sink)


def probe_call_memory(
    torch_mod,
    stream,
    prepared,
    *,
    pre_prepare_allocated: int,
    flush_buffer_bytes: int = 0,
    capture_cpu_outputs: bool = False,
    max_output_bytes: int = 0,
    digest_fn=None,
    on_eager_outputs=None,
) -> tuple[dict[str, int], dict | None]:
    """Run one steady-state single-call memory probe on ``stream`` outside CUDA Graph pools."""
    from .adapters import prepared_memory_footprint, tensor_logical_bytes

    post_warmup_allocated = int(torch_mod.cuda.memory_allocated())
    footprint = prepared_memory_footprint(prepared)
    single_input_bytes = footprint["single_input_bytes"]
    saved_state_bytes = footprint["saved_state_bytes"]
    prepared_tensors_bytes = footprint["prepared_tensors_bytes"]

    resets = getattr(prepared, "resets", None)
    run0 = prepared.runs[0] if getattr(prepared, "runs", None) else prepared.run
    if resets:
        with torch_mod.cuda.stream(stream), torch_mod.inference_mode():
            resets[0]()
        torch_mod.cuda.current_stream().wait_stream(stream)
        torch_mod.cuda.synchronize()
    pre_call_allocated = int(torch_mod.cuda.memory_allocated())
    torch_mod.cuda.reset_peak_memory_stats()
    with torch_mod.cuda.stream(stream), torch_mod.inference_mode():
        single_out = run0()
    torch_mod.cuda.current_stream().wait_stream(stream)
    torch_mod.cuda.synchronize()
    single_call_peak = int(torch_mod.cuda.max_memory_allocated())
    output_bytes = tensor_logical_bytes(single_out)

    extra = None
    if digest_fn is not None or on_eager_outputs is not None or capture_cpu_outputs:
        out_contract = [{"shape": list(o.shape), "dtype": str(o.dtype)} for o in single_out]
        out_digest = digest_fn(single_out) if digest_fn is not None else None
        cpu_outputs = (
            tuple(o.detach().cpu().contiguous() for o in single_out)
            if (capture_cpu_outputs and output_bytes <= max_output_bytes)
            else None
        )
        if on_eager_outputs is not None:
            on_eager_outputs(single_out, output_bytes, out_contract, out_digest)
        extra = {
            "output_bytes": output_bytes,
            "out_contract": out_contract,
            "out_digest": out_digest,
            "cpu_outputs": cpu_outputs,
        }

    del single_out
    torch_mod.cuda.synchronize()

    pre_prep = max(0, int(pre_prepare_allocated))
    persistent_workspace_bytes = max(
        0, post_warmup_allocated - pre_prep - prepared_tensors_bytes - int(flush_buffer_bytes)
    )
    call_peak_delta_bytes = max(0, single_call_peak - pre_call_allocated)
    transient_bytes = max(0, call_peak_delta_bytes - output_bytes)
    active_peak_bytes = saved_state_bytes + call_peak_delta_bytes
    working_set_peak_bytes = single_input_bytes + persistent_workspace_bytes + active_peak_bytes
    mem = {
        "pre_prepare_allocated": pre_prep,
        "post_warmup_allocated": post_warmup_allocated,
        "prepared_tensors_bytes": prepared_tensors_bytes,
        "flush_buffer_bytes": int(flush_buffer_bytes),
        "pre_call_allocated": pre_call_allocated,
        "single_call_peak": single_call_peak,
        "single_input_bytes": single_input_bytes,
        "output_bytes": output_bytes,
        "saved_state_bytes": saved_state_bytes,
        "persistent_workspace_bytes": persistent_workspace_bytes,
        "call_peak_delta_bytes": call_peak_delta_bytes,
        "transient_bytes": transient_bytes,
        "active_peak_bytes": active_peak_bytes,
        "working_set_peak_bytes": working_set_peak_bytes,
    }
    return mem, extra


def measure(prepared, config, *, require_exact=True, pilot_only=False, pre_prepare_allocated=0, collect_route=True):
    import torch
    from ._metrics import byte_metrics
    from .adapters import unique_storage_bytes
    cache = cache_sizes(config["cache_policy"], device_l2(torch),
                        config.get("l2_bytes", 0), config.get("flush_bytes", 0))
    flush, flush_state = make_flush(torch, cache["flush_bytes"])
    if flush_state is not None:
        cache["method"] = "read-only FP32 reduction sweep before every single timed invocation"
    # Stateless pilot. Stateful adapters must supply a reset inside capture before
    # the flush; they are deliberately not accepted by this version.
    reset = lambda: None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    n_warmup = int(config["warmup"])
    last_warmup_ms = None
    w_begin = w_end = None
    start_wall = time.monotonic()
    with torch.cuda.stream(stream), torch.inference_mode():
        for i in range(n_warmup):
            flush()
            if i == n_warmup - 1:
                w_begin = torch.cuda.Event(enable_timing=True)
                w_end = torch.cuda.Event(enable_timing=True)
                w_begin.record(stream)
                prepared.run()
                w_end.record(stream)
            else:
                prepared.run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    warmup_s = time.monotonic() - start_wall
    if w_begin is not None and w_end is not None:
        last_warmup_ms = float(w_begin.elapsed_time(w_end))

    def graphs(k):
        full = torch.cuda.CUDAGraph()
        resets = getattr(prepared, "resets", None)
        outputs = capture_body(torch, full, stream, prepared.runs, k, flush, reset, prepared.repeat, resets)
        control = None
        if flush_state is not None or resets:
            control = torch.cuda.CUDAGraph()
            capture_body(torch, control, stream, [lambda: ()], k, flush, reset, prepared.repeat, resets)
        torch.cuda.synchronize()
        return full, control, outputs

    def run_samples(full, control, k, count):
        time_control = (lambda: replay_ms(torch, control, stream)) if control is not None else (lambda: 0.0)
        return difference_samples(lambda: replay_ms(torch, full, stream), time_control, count, k)

    if pilot_only:
        k = 16
        full, control, _ = graphs(k)
        for _ in range(2):
            run_samples(full, control, k, 2)
        pilot, _, _ = run_samples(full, control, k, max(5, config["warmup"]))
        return {"pilot_ms": [max(v, 1e-6) for v in pilot], "pilot_invocations": k,
                "cache": cache, "warmup_s": warmup_s}

    calibration_pilot = None
    k = config["invocations_per_sample"]
    if k == "auto":
        # Folded Round-0 inline calibration: reuse this already-warmed-up process instead of
        # launching 2 extra calibration subprocesses. Time `est_call_ms` from ONLY the final
        # warmup call (excludes Round-0 JIT/AOT compile latency on iteration 0), and cap K /
        # target_ms so a 10x-62x faster candidate cannot oversize K for the slower baseline.
        target_ms = float(config.get("target_sample_ms", 10.0))
        inline_target_ms = min(target_ms, float(config.get("inline_target_sample_ms", INLINE_CALIBRATE_TARGET_MS)))
        inline_max_k = min(4000, max(1, int(config.get("inline_max_invocations", INLINE_CALIBRATE_MAX_K))))
        est_call_ms = (
            last_warmup_ms
            if (last_warmup_ms is not None and math.isfinite(last_warmup_ms) and last_warmup_ms > 0.0)
            else 0.0
        )
        pilot_k = 1 if est_call_ms >= max(2.0, inline_target_ms / 4.0) else 16
        p_full, p_ctrl, _ = graphs(pilot_k)
        for _ in range(2):
            run_samples(p_full, p_ctrl, pilot_k, 2)
        pilot_raw, _, _ = run_samples(p_full, p_ctrl, pilot_k, max(5, config["warmup"]))
        pilot_ms = [max(v, 1e-6) for v in pilot_raw]
        del p_full, p_ctrl
        torch.cuda.synchronize()
        raw_median = sorted(pilot_raw)[len(pilot_raw) // 2]
        if raw_median <= 0.0 and est_call_ms > 0.0:
            pilot_median = est_call_ms
        else:
            pilot_median = max(raw_median, 1e-6)
        k = choose_invocations([pilot_median], inline_target_ms, limit=inline_max_k)
        calibration_pilot = {
            "pilot_ms": pilot_ms,
            "pilot_median_ms": pilot_median,
            "pilot_invocations": pilot_k,
            "last_warmup_ms": last_warmup_ms,
            "target_sample_ms": inline_target_ms,
            "max_invocations": inline_max_k,
            "invocations_per_sample": k,
        }
    if type(k) is not int or k < 1:
        raise ValueError("worker requires a resolved integer invocations_per_sample")

    # Steady-state single-call peak memory probe on `stream` before CUDA Graph capture
    # so Graph pool allocations and timing replay are completely unperturbed.
    flush_buffer_bytes = unique_storage_bytes(flush_state) if flush_state is not None else 0
    probe_mem, _ = probe_call_memory(
        torch, stream, prepared, pre_prepare_allocated=pre_prepare_allocated, flush_buffer_bytes=flush_buffer_bytes
    )

    resident = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    full, control, outputs = graphs(k)
    capture_peak = int(torch.cuda.max_memory_allocated())
    post_capture = int(torch.cuda.memory_allocated())

    # Capture-replay equality on changed input, checked over the full visible
    # population. This is one graph edge only, never a complete P-D-F Gate 1.
    # Baselines are not required to be invariant: their result is recorded only.
    # Every input copy is changed, so the check holds whichever copy ran last.
    flats = [t.reshape(-1) for t in prepared.mutable_inputs]
    saved = flats[0][0].clone()
    for x in flats:
        x[0].add_(1)
    full.replay()
    torch.cuda.synchronize()
    copied = tuple(o.clone() for o in outputs)
    last = (k * prepared.repeat - 1) % len(prepared.runs)
    with torch.inference_mode():
        if getattr(prepared, "resets", None):
            prepared.resets[last]()        # the graph's last body ran on freshly reset state; so must the eager one
        eager = prepared.runs[last]()
    checks = [byte_metrics(a, b) for a, b in zip(copied, eager)]
    if require_exact and (len(copied) != len(eager) or not all(c["exact"] for c in checks)):
        raise AssertionError(f"changed-input Graph mismatch: {checks}")
    for x in flats:
        x[0].copy_(saved)
    del copied, eager, saved, flats
    torch.cuda.synchronize()
    run_samples(full, control, k, max(2, config["warmup"]))
    samples, full_ms, control_ms = run_samples(full, control, k, config["samples"])
    torch.cuda.synchronize()

    # Profile only after timing on round 0; later rounds skip CUPTI init/teardown overhead.
    if collect_route:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            full.replay()
            torch.cuda.synchronize()
        kernels = sorted({event.name for event in profiler.events()
                          if getattr(event.device_type, "name", "") == "CUDA"})
        if not kernels:
            raise RuntimeError("profiler produced no CUDA route evidence")
    else:
        kernels = ["(verified_in_round_0)"]
    result = {"samples_ms": samples, "invocations_per_sample": k, "input_copies": len(prepared.runs),
              "sample_unit": "(full Graph replay - eviction-only Graph replay) / invocations_per_sample",
              "full_replay_ms": full_ms, "control_replay_ms": control_ms,
              "cache": cache, "warmup_s": warmup_s,
              "changed_input_graph": checks, "graph_exact_required": require_exact,
              "graph_exact": len(checks) == len(outputs) and all(c.get("exact") for c in checks),
              "kernel_names": kernels,
              "profile_includes_cache_sweep": bool(cache["flush_bytes"]),
              "profile_includes_state_reset": bool(getattr(prepared, "resets", None)),
              "memory": {"pre_capture_allocated": resident, "capture_peak_allocated": capture_peak,
                         "post_capture_allocated": post_capture,
                         "reserved_bytes": int(torch.cuda.memory_reserved()),
                         "scope": "PyTorch allocator; includes cache sweep buffer, K-invocation and control graph pools",
                         **probe_mem},
              "timing_scope": ("graph difference: K x (reset, flush, arithmetic) minus K x (reset, flush); "
                               "includes the arithmetic kernels and their in-graph dependency gaps; replay order alternates")}
    if calibration_pilot is not None:
        result["calibration_pilot"] = calibration_pilot
    return result, outputs
