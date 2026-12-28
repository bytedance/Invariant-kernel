# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU unit and contract tests for FSDP2 CPU-offload 0-ULP performance optimizations."""

from __future__ import annotations

import importlib
import os
import socket
import threading
import time
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from invariant_kernel.integrations.veomni import fsdp2_cpu_offload_opt as offload_opt
from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
    _AsyncCpuGradAccumulator,
    _ForwardPipelinedCpuAdamWExecutor,
    _post_reduce_accumulate_async_cpu,
    _scoped_cpu_threads,
    apply_gpu_numa_affinity,
    backward_overlapped_cpu_adamw_step,
    configure_cpu_offload_adamw,
    deferred_cpu_grad_clip,
    drain_async_cpu_grad_acc,
    drain_forward_pipelined_cpu_adamw,
    enable_backward_overlapped_cpu_adamw,
    install_fast_cpu_clip_grad_norm_patch,
    install_fsdp2_async_grad_acc_patch,
    install_fsdp2_cpu_offload_opt,
    install_fsdp2_forward_pipeline_patch,
    optimal_cpu_offload_threads,
    optimal_pipelined_cpu_adamw_threads,
    release_async_cpu_grad_acc_buffers,
    summarize_cpu_offload_adamw_state_config,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeEvent:
    """CPU-only mock CUDA event supporting delayed completion and error injection."""

    def __init__(
        self,
        *,
        gate: threading.Event | None = None,
        error: BaseException | None = None,
        on_sync: list[str] | None = None,
        tag: str = "ev",
    ) -> None:
        self._gate = gate
        self._error = error
        self._on_sync = on_sync
        self._tag = tag
        self.synced = False

    def synchronize(self) -> None:
        if self._gate is not None:
            assert self._gate.wait(timeout=5.0), f"Timed out waiting on fake event {self._tag}"
        if self._on_sync is not None:
            self._on_sync.append(self._tag)
        self.synced = True
        if self._error is not None:
            raise self._error


class _FakeStream:
    """CPU-only mock CUDA stream recording fake events and tracking waits."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        self._gate = gate
        self.waited_events: list[object] = []
        self.recorded_events: list[_FakeEvent] = []

    def wait_event(self, event: object) -> None:
        self.waited_events.append(event)

    def record_event(self) -> _FakeEvent:
        ev = _FakeEvent(gate=self._gate, tag=f"stream_ev_{len(self.recorded_events)}")
        self.recorded_events.append(ev)
        return ev


class _MulSpyTensor(torch.Tensor):
    """Tensor subclass counting in-place ``mul_`` / ``_foreach_mul_`` invocations."""

    mul_calls: int = 0

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        name = getattr(func, "__name__", "")
        if name in ("mul_", "_foreach_mul_"):
            cls.mul_calls += 1
        return super().__torch_function__(func, types, args, kwargs)


class _RefCarrier:
    """Weak-referenceable wrapper carrying a flat gradient source tensor."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


# ---------------------------------------------------------------------------
# Component A — Physical-Core Thread Derivation & Scoped Context Manager
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_optimal_cpu_offload_threads_derivation_and_fallbacks(monkeypatch) -> None:
    """Auto-derive phys_cores // local_world_size across host & topology fallbacks."""
    # Direct physical-core count check with explicit local_world_size.
    monkeypatch.setattr(offload_opt, "_detect_physical_cpu_cores", lambda: 108)
    assert optimal_cpu_offload_threads(local_world_size=8) == 13
    assert optimal_cpu_offload_threads(local_world_size=4) == 27
    assert optimal_cpu_offload_threads(local_world_size=1) == 108
    # Floor at 1 even when local_world_size exceeds physical core count.
    assert optimal_cpu_offload_threads(local_world_size=256) == 1

    # Verify _detect_local_world_size clamping (1, 4, 8, 32=4x8, 64=8x8, CPU-only).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    for world_size, expected_lws in [(1, 1), (4, 4), (8, 8), (32, 8), (64, 8)]:
        monkeypatch.setattr(dist, "get_world_size", lambda ws=world_size: ws)
        assert offload_opt._detect_local_world_size() == expected_lws
        assert optimal_cpu_offload_threads() == max(1, 108 // expected_lws)

    # Ray per-GPU isolation: device_count() == 1 while host has 8 /dev/nvidia* nodes.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(offload_opt, "_detect_host_nvidia_gpus", lambda: 8)
    for world_size, expected_lws in [(1, 1), (4, 4), (8, 8), (32, 8), (64, 8)]:
        monkeypatch.setattr(dist, "get_world_size", lambda ws=world_size: ws)
        assert offload_opt._detect_local_world_size() == expected_lws
        assert optimal_cpu_offload_threads() == max(1, 108 // expected_lws)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)

    # Uninitialized dist with 8 GPUs -> 8 local ranks.
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    assert offload_opt._detect_local_world_size() == 8

    # CPU-only host -> dist world size if initialized, else 1.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert offload_opt._detect_local_world_size() == 1
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    assert offload_opt._detect_local_world_size() == 2

    # Verify os.cpu_count() // 2 fallback when psutil and sysfs are unavailable.
    monkeypatch.undo()
    monkeypatch.setattr(offload_opt.glob, "glob", lambda _pat: [])
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    import builtins

    real_import = builtins.__import__

    def _no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("psutil unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_psutil)
    assert offload_opt._detect_physical_cpu_cores() == 16


@pytest.mark.trainer
@pytest.mark.contract
def test_scoped_cpu_threads_restores_on_exit_and_exception() -> None:
    """_scoped_cpu_threads restores previous thread count cleanly and never touches OMP_NUM_THREADS."""
    orig_threads = torch.get_num_threads()
    orig_omp = os.environ.get("OMP_NUM_THREADS")
    try:
        torch.set_num_threads(1)
        assert torch.get_num_threads() == 1

        with _scoped_cpu_threads(4) as active:
            assert active == 4
            assert torch.get_num_threads() == 4
            # Nested re-entry restores inner then outer.
            with _scoped_cpu_threads(2) as inner:
                assert inner == 2
                assert torch.get_num_threads() == 2
            assert torch.get_num_threads() == 4
        assert torch.get_num_threads() == 1

        # Exception safety.
        with pytest.raises(ValueError, match="boom"):
            with _scoped_cpu_threads(5):
                assert torch.get_num_threads() == 5
                raise ValueError("boom")
        assert torch.get_num_threads() == 1
        assert os.environ.get("OMP_NUM_THREADS") == orig_omp
    finally:
        torch.set_num_threads(orig_threads)


# ---------------------------------------------------------------------------
# Component B — Bit-Exact 0-ULP Async Pinned Double-Buffered Grad Accumulation
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_async_grad_accumulator_multi_mb_fifo_0ulp_and_multi_view() -> None:
    """Multi-MB FIFO accumulation matches synchronous ((g1 + g2) + g3) + g4 bit-for-bit (0-ULP)."""
    gen = torch.Generator().manual_seed(2026)

    # Mix large and tiny magnitudes so FP32 addition is genuinely non-associative
    # ((g1 + g2) + g3 != g1 + (g2 + g3)), proving strict FIFO execution.
    shapes = [(7, 13), (5,), (3, 4, 6)]
    strides = [
        (13, 1),
        (1,),
        (24, 6, 1),
    ]
    # Include inter-param padding gaps matching FSDP2 padded_sharded_numel layout.
    offsets = [0, 100, 120]
    flat_len = 120 + 72 + 8

    mb_flats: list[torch.Tensor] = []
    for scale in (1e4, 1.0, 1e-3, -1e4 + 0.25):
        raw = torch.randn((flat_len,), generator=gen, dtype=torch.float32) * scale
        mb_flats.append(raw)

    # Synchronous FP32 reference: MB1 initializes, MB2..MB4 accumulate in strict order.
    ref_dsts = [
        torch.as_strided(mb_flats[0], sz, st, off).clone()
        for off, sz, st in zip(offsets, shapes, strides)
    ]
    for flat in mb_flats[1:]:
        for dst, off, sz, st in zip(ref_dsts, offsets, shapes, strides):
            dst.add_(torch.as_strided(flat, sz, st, off))

    # Async accumulator with MB1 initial values, MB2..MB4 enqueued via worker thread.
    async_dsts = [
        torch.as_strided(mb_flats[0], sz, st, off).clone()
        for off, sz, st in zip(offsets, shapes, strides)
    ]
    acc = _AsyncCpuGradAccumulator(pool_size=3, queue_maxsize=2, pin_memory=False, num_threads=4)
    try:
        views = [
            (dst, off, sz, st)
            for dst, off, sz, st in zip(async_dsts, offsets, shapes, strides)
        ]
        for flat in mb_flats[1:]:
            acc.enqueue(flat, views, record_event_fn=lambda: _FakeEvent())
        acc.drain()

        assert acc._enqueued_jobs == 3
        assert acc._completed_jobs == 3
        for idx, (got, ref) in enumerate(zip(async_dsts, ref_dsts)):
            assert torch.equal(got, ref), f"0-ULP mismatch on param view {idx}"
    finally:
        acc.shutdown()


@pytest.mark.trainer
@pytest.mark.contract
def test_async_grad_accumulator_backpressure_buffer_growth_and_ref_release() -> None:
    """Verify bounded backpressure (> maxsize enqueues), lazy buffer growth, and ref release."""
    acc = _AsyncCpuGradAccumulator(pool_size=3, queue_maxsize=2, pin_memory=False, num_threads=2)
    try:
        gate = threading.Event()
        dst = torch.zeros((64,), dtype=torch.float32)
        ref = torch.zeros((64,), dtype=torch.float32)

        # Enqueue 8 jobs (exceeds pool_size=3 and queue_maxsize=2) from a producer thread
        # while the first event is gated, verifying backpressure blocks cleanly and resumes.
        producer_done = threading.Event()
        producer_error: list[BaseException] = []
        enqueued_count = [0]

        carriers_weak: list[weakref.ref] = []

        def _producer() -> None:
            try:
                for step in range(8):
                    # Grow flat size on step 4 to exercise lazy buffer growth.
                    flat_len = 64 if step < 4 else 256
                    src = torch.full((flat_len,), float(step + 1), dtype=torch.float32)
                    ref.add_(src[:64])
                    carrier = _RefCarrier(src)
                    carriers_weak.append(weakref.ref(carrier))

                    host_flat = acc.acquire_buffer(flat_len)
                    host_flat[:flat_len].copy_(src)
                    ev = _FakeEvent(gate=gate if step == 0 else None, tag=f"step_{step}")
                    acc.enqueue_copied(ev, host_flat, [(dst, 0, (64,), (1,))], carrier)
                    del carrier
                    enqueued_count[0] += 1
            except BaseException as exc:  # pragma: no cover - surfaced by assertion
                producer_error.append(exc)
            finally:
                producer_done.set()

        t = threading.Thread(target=_producer)
        t.start()
        # Give producer time to fill pool_size=3 slots and block on backpressure.
        time.sleep(0.05)
        assert not producer_done.is_set(), "Producer should block on bounded pool backpressure"
        assert enqueued_count[0] <= 3

        gate.set()
        t.join(timeout=5.0)
        assert producer_done.is_set()
        assert not producer_error, f"Producer error: {producer_error[0]!r}"

        acc.drain()
        assert torch.equal(dst, ref)
        # All 3 pool slots returned and capacities grew to >= 256 without leaking slots.
        assert len(acc._free_buffers) == 3
        assert max(b.numel() for b in acc._free_buffers if b is not None) >= 256
        # All reduce_output references were dropped by worker.
        assert all(w() is None for w in carriers_weak)
    finally:
        acc.shutdown()


@pytest.mark.trainer
@pytest.mark.contract
def test_async_grad_accumulator_exception_propagation_and_recovery() -> None:
    """Worker exceptions are never swallowed, never deadlock, and preserve pool slots."""
    acc = _AsyncCpuGradAccumulator(pool_size=3, queue_maxsize=2, pin_memory=False, num_threads=2)
    try:
        dst = torch.zeros((16,), dtype=torch.float32)
        src = torch.ones((16,), dtype=torch.float32)

        bad_event = _FakeEvent(error=RuntimeError("simulated D2H failure"))
        acc.enqueue(src, [(dst, 0, (16,), (1,))], record_event_fn=lambda: bad_event)

        with pytest.raises(RuntimeError, match="simulated D2H failure"):
            acc.drain()

        # Pool slots were NOT leaked and accumulator remains usable after surfacing the error.
        assert len(acc._free_buffers) == 3
        acc.enqueue(src * 3.0, [(dst, 0, (16,), (1,))], record_event_fn=lambda: _FakeEvent())
        acc.drain()
        assert torch.equal(dst, torch.full((16,), 3.0, dtype=torch.float32))
    finally:
        acc.shutdown()


@pytest.mark.trainer
@pytest.mark.contract
def test_post_reduce_mixed_group_and_fsdp2_patch_idempotency() -> None:
    """Verify mixed-param _post_reduce_accumulate_async_cpu and idempotent FSDP2 patching."""
    port = _free_port()
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    acc = _AsyncCpuGradAccumulator(pool_size=3, queue_maxsize=2, pin_memory=False, num_threads=2)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        mesh = init_device_mesh("cpu", (1,))

        def _make_dt(t: torch.Tensor) -> DTensor:
            return DTensor.from_local(t, mesh, [Shard(0)])

        def _make_param_stub(
            shape: tuple[int, ...],
            *,
            initial_grad: torch.Tensor | None,
            hooks: dict | None = None,
            prior_event: _FakeEvent | None = None,
        ) -> SimpleNamespace:
            sharded_param = SimpleNamespace(
                grad=_make_dt(initial_grad) if initial_grad is not None else None,
                _post_accumulate_grad_hooks=hooks or {},
            )
            stride = tuple(torch.empty(shape).stride())
            return SimpleNamespace(
                offload_to_cpu=True,
                pin_memory=False,
                sharded_size=torch.Size(shape),
                contiguous_sharded_stride=stride,
                sharded_param=sharded_param,
                grad_offload_event=prior_event,
                to_sharded_dtensor=lambda t: _make_dt(t),
            )

        sync_log: list[str] = []
        prior_ev = _FakeEvent(on_sync=sync_log, tag="mb1_offload")
        hook_calls: list[torch.Tensor] = []

        g0_init = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        g2_init = torch.full((4,), 10.0, dtype=torch.float32)

        p0 = _make_param_stub((3, 4), initial_grad=g0_init.clone(), prior_event=prior_ev)
        p1 = _make_param_stub((6,), initial_grad=None)
        p2 = _make_param_stub(
            (4,),
            initial_grad=g2_init.clone(),
            hooks={0: lambda sp: hook_calls.append(sp.grad.to_local().clone())},
        )
        p3 = _make_param_stub((0, 4), initial_grad=torch.empty((0, 4), dtype=torch.float32))

        reduce_out = torch.arange(1, 23, dtype=torch.float32)  # 12 + 6 + 4 + 0 = 22
        padded_sizes = [torch.Size((3, 4)), torch.Size((6,)), torch.Size((4,)), torch.Size((0, 4))]
        stream = _FakeStream()

        post_ev = _post_reduce_accumulate_async_cpu(
            reduce_output=reduce_out,
            padded_unsharded_sizes=padded_sizes,
            fsdp_params=[p0, p1, p2, p3],
            world_size=1,
            post_reduce_stream=stream,
            accumulator=acc,
            allow_cpu_reduce_for_test=True,
        )
        acc.drain()

        assert post_ev in stream.recorded_events
        assert p0.grad_offload_event is None
        assert prior_ev in stream.waited_events
        assert "mb1_offload" in sync_log
        assert torch.equal(
            p0.sharded_param.grad.to_local(),
            g0_init + reduce_out[:12].reshape(3, 4),
        )
        assert torch.equal(p1.sharded_param.grad.to_local(), reduce_out[12:18])
        assert torch.equal(p2.sharded_param.grad.to_local(), g2_init + reduce_out[18:22])
        assert len(hook_calls) == 1
        assert torch.equal(hook_calls[0], g2_init + reduce_out[18:22])
        assert p3.sharded_param.grad.to_local().numel() == 0

        # Idempotent patch installation across _fsdp_collectives & _fsdp_param_group.
        s1 = install_fsdp2_async_grad_acc_patch()
        assert s1 == {"foreach_reduce_patched": True, "finalize_backward_patched": True}
        from torch.distributed.fsdp._fully_shard import (
            _fsdp_collectives as fc,
            _fsdp_param_group as fpg,
        )

        fn_ref = fc.foreach_reduce
        fin_ref = fpg.FSDPParamGroup.finalize_backward
        assert fpg.foreach_reduce is fn_ref
        assert getattr(fn_ref, "_fsdp2_async_grad_acc_patched", False)
        assert getattr(fin_ref, "_fsdp2_async_grad_acc_patched", False)

        s2 = install_fsdp2_async_grad_acc_patch()
        assert s2 == s1
        assert fc.foreach_reduce is fn_ref
        assert fpg.foreach_reduce is fn_ref
        assert fpg.FSDPParamGroup.finalize_backward is fin_ref
    finally:
        acc.shutdown()
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Component C.1 — CPU AdamW(fused=True, foreach=False) + Drain + Thread Scope
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_configure_cpu_offload_adamw_flat_multi_fallback_and_determinism() -> None:
    """Verify CPU AdamW fused=True/foreach=False, fallback, thread determinism, and drain."""
    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)

        # 1. Flat & MultiOptimizer with foreach=True / None / False -> fused=True, foreach=False.
        p_t = nn.Parameter(torch.randn(32, dtype=torch.float32))
        p_n = nn.Parameter(torch.randn(32, dtype=torch.bfloat16))
        p_f = nn.Parameter(torch.empty(0, dtype=torch.float32))
        p_nc = nn.Parameter(torch.randn(8, 8, dtype=torch.float32).t())
        opt_t = torch.optim.AdamW([p_t], lr=1e-3, foreach=True)
        opt_n = torch.optim.AdamW([p_n], lr=1e-3, foreach=None)
        opt_f = torch.optim.AdamW([p_f, p_nc], lr=1e-3, foreach=False)
        multi = SimpleNamespace(optimizers_dict={"a": opt_t, "b": opt_n, "c": opt_f})

        summary = configure_cpu_offload_adamw(multi)
        assert summary["fused_enabled"] == 3
        assert summary["foreach_disabled"] == 2
        assert summary["fallback_single_tensor"] == 0
        for opt in (opt_t, opt_n, opt_f):
            assert opt.param_groups[0]["fused"] is True
            assert opt.param_groups[0]["foreach"] is False

        # Idempotent second call does not double-wrap step/zero_grad.
        step_before = opt_t.step
        zero_before = opt_t.zero_grad
        summary2 = configure_cpu_offload_adamw(multi)
        assert summary2["fused_enabled"] == 0
        assert summary2["foreach_disabled"] == 0
        assert opt_t.step is step_before
        assert opt_t.zero_grad is zero_before

        # Execute real CPU fused steps across FP32, BF16, empty, and non-contiguous params.
        for p in (p_t, p_n, p_f, p_nc):
            p.grad = torch.randn_like(p)
        for opt in (opt_t, opt_n, opt_f):
            opt.step()
            opt.zero_grad(set_to_none=True)
        assert torch.get_num_threads() == 1

        # 2. Fallback when differentiable=True or capturable=True -> fused=False, foreach=False.
        p_diff = torch.randn(16, dtype=torch.float32, requires_grad=False)
        opt_diff = torch.optim.AdamW([p_diff], lr=1e-3, differentiable=True, foreach=False)
        s_diff = configure_cpu_offload_adamw(opt_diff)
        assert s_diff["fallback_single_tensor"] == 1
        assert opt_diff.param_groups[0]["fused"] is False
        assert opt_diff.param_groups[0]["foreach"] is False
        p_diff.grad = torch.randn_like(p_diff)
        opt_diff.step()

        p_cap = nn.Parameter(torch.randn(16, dtype=torch.float32))
        opt_cap = torch.optim.AdamW([p_cap], lr=1e-3, capturable=True, foreach=True)
        s_cap = configure_cpu_offload_adamw(opt_cap)
        assert s_cap["fallback_single_tensor"] == 1
        assert s_cap["foreach_disabled"] == 1
        assert opt_cap.param_groups[0]["fused"] is False
        assert opt_cap.param_groups[0]["foreach"] is False

        # 3. Exact 0-ULP determinism across CPU thread counts (T=1 vs T=4 vs T=optimal).
        gen = torch.Generator().manual_seed(77)
        w0 = torch.randn((256, 64), generator=gen, dtype=torch.float32)
        g0 = torch.randn((256, 64), generator=gen, dtype=torch.float32)
        results: list[torch.Tensor] = []
        for n_threads in (1, 4, max(2, optimal_cpu_offload_threads(local_world_size=8))):
            p = nn.Parameter(w0.clone())
            p.grad = g0.clone()
            opt = torch.optim.AdamW([p], lr=1e-3, weight_decay=0.01, foreach=True)
            configure_cpu_offload_adamw(opt)
            with _scoped_cpu_threads(n_threads):
                # Call underlying step directly at exact n_threads to test thread-count invariance.
                opt.step._original_step()
            results.append(p.detach().clone())
        for r in results[1:]:
            assert torch.equal(results[0], r), "CPU fused AdamW must be 0-ULP across thread counts"
    finally:
        torch.set_num_threads(orig_threads)


@pytest.mark.trainer
@pytest.mark.contract
def test_configure_cpu_offload_adamw_dtensor_and_async_drain_before_step_and_zero_grad(
    monkeypatch,
) -> None:
    """CPU DTensor fused AdamW runs cleanly and drains pending async grad acc before step/zero_grad."""
    port = _free_port()
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    acc = _AsyncCpuGradAccumulator(pool_size=3, queue_maxsize=2, pin_memory=False, num_threads=2)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        monkeypatch.setattr(offload_opt, "_GLOBAL_ACC", acc)
        monkeypatch.setattr(offload_opt, "_GLOBAL_ACC_PID", os.getpid())

        mesh = init_device_mesh("cpu", (1,))
        w_init = torch.ones((16,), dtype=torch.float32)
        p = nn.Parameter(DTensor.from_local(w_init.clone(), mesh, [Shard(0)]))
        p.grad = DTensor.from_local(torch.ones((16,), dtype=torch.float32), mesh, [Shard(0)])

        opt = torch.optim.AdamW([p], lr=1e-2, foreach=True)
        configure_cpu_offload_adamw(opt)
        assert opt.param_groups[0]["fused"] is True
        assert opt.param_groups[0]["foreach"] is False

        # Queue a delayed background accumulation (+2.0) into p.grad before opt.step().
        gate = threading.Event()
        src = torch.full((16,), 2.0, dtype=torch.float32)
        acc.enqueue(
            src,
            [(p.grad._local_tensor, 0, (16,), (1,))],
            record_event_fn=lambda: _FakeEvent(gate=gate),
        )
        threading.Timer(0.03, gate.set).start()

        # opt.step() MUST drain first so it sees grad == 3.0 (not racing at 1.0)!
        opt.step()
        assert torch.equal(p.grad.to_local(), torch.full((16,), 3.0, dtype=torch.float32))
        assert not torch.equal(p.to_local(), w_init)

        # Queue another delayed accumulation before zero_grad(); zero_grad MUST drain first.
        gate2 = threading.Event()
        acc.enqueue(
            src,
            [(p.grad._local_tensor, 0, (16,), (1,))],
            record_event_fn=lambda: _FakeEvent(gate=gate2),
        )
        threading.Timer(0.03, gate2.set).start()
        opt.zero_grad(set_to_none=False)
        assert torch.equal(p.grad.to_local(), torch.zeros((16,), dtype=torch.float32))
    finally:
        acc.shutdown()
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Component C.2 — Fast MKL torch.dot CPU clip_grad_norm_ (Skip mul_(1.0))
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_fast_cpu_clip_grad_norm_exact_l2_and_skips_mul_one(monkeypatch) -> None:
    """Verify MKL torch.dot L2 norm vs FP64, zero mul_ when unclipped, exact scaling when clipped."""
    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")

    status = install_fast_cpu_clip_grad_norm_patch()
    assert status["torch_clip_grads_with_norm_patched"] is True
    assert status["veomni_local_pth_sum_patched"] is True

    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)

        # 1. Exact L2 norm accuracy vs FP64 across contiguous FP32, non-contiguous, BF16, FP16, empty.
        gen = torch.Generator().manual_seed(99)
        p_fp32 = nn.Parameter(torch.zeros((64, 32), dtype=torch.float32))
        p_fp32.grad = torch.randn((64, 32), generator=gen, dtype=torch.float32) * 0.01

        p_nc = nn.Parameter(torch.zeros((16, 16), dtype=torch.float32))
        p_nc.grad = torch.randn((16, 16), generator=gen, dtype=torch.float32).t() * 0.01

        p_bf16 = nn.Parameter(torch.zeros((32,), dtype=torch.bfloat16))
        p_bf16.grad = torch.randn((32,), generator=gen, dtype=torch.float32).to(torch.bfloat16) * 0.01

        p_empty = nn.Parameter(torch.empty((0,), dtype=torch.float32))
        p_empty.grad = torch.empty((0,), dtype=torch.float32)

        params = [p_fp32, p_nc, p_bf16, p_empty]
        monkeypatch.setattr(veomni_clip_mod, "get_device_type", lambda: "cpu")

        pth_sum = veomni_clip_mod._local_pth_sum(params, 2.0)
        assert pth_sum.device.type == "cpu"
        assert pth_sum.dtype == torch.float32
        assert torch.get_num_threads() == 1

        ref_sq_fp64 = sum(
            float((p.grad.double() ** 2).sum()) for p in params if p.grad is not None and p.grad.numel() > 0
        )
        got_norm = float(pth_sum.sqrt().item())
        ref_norm = ref_sq_fp64 ** 0.5
        assert abs(got_norm - ref_norm) / ref_norm < 1e-5

        # 2. Verify mul_ is NOT called when total_norm <= max_norm (clip_coef >= 1.0).
        _MulSpyTensor.mul_calls = 0
        spy_p1 = nn.Parameter(torch.zeros((128,), dtype=torch.float32))
        spy_p2 = nn.Parameter(torch.zeros((64,), dtype=torch.float32))
        spy_g1 = torch.full((128,), 0.02, dtype=torch.float32).as_subclass(_MulSpyTensor)
        spy_g2 = torch.full((64,), 0.02, dtype=torch.float32).as_subclass(_MulSpyTensor)
        spy_p1.grad = spy_g1
        spy_p2.grad = spy_g2
        before_g1 = spy_g1.clone()
        before_g2 = spy_g2.clone()

        class _FakeModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = spy_p1
                self.w2 = spy_p2
                self._fsdp_cpu_offload_enabled = True

        fake_ps = SimpleNamespace(dp_mode="fsdp2", dp_replicate_enabled=False, fsdp_group=None)
        monkeypatch.setattr(veomni_clip_mod, "get_parallel_state", lambda: fake_ps)

        model = _FakeModel()
        total_norm_unclipped = veomni_clip_mod.clip_grad_norm(model, max_norm=1.0, norm_type=2.0)
        assert float(total_norm_unclipped.item()) < 0.5
        assert _MulSpyTensor.mul_calls == 0, "Unclipped CPU clip_grad_norm_ MUST skip mul_(1.0)!"
        assert torch.equal(spy_p1.grad, before_g1)
        assert torch.equal(spy_p2.grad, before_g2)

        # Also test max_norm=inf (used by multi-module norm queries): must skip mul_.
        veomni_clip_mod.clip_grad_norm(model, max_norm=float("inf"), norm_type=2.0)
        assert _MulSpyTensor.mul_calls == 0

        # 3. Verify exact scaling when total_norm > max_norm (clip_coef < 1.0).
        _MulSpyTensor.mul_calls = 0
        spy_p1.grad = torch.full((128,), 1.0, dtype=torch.float32).as_subclass(_MulSpyTensor)
        spy_p2.grad = torch.full((64,), 1.0, dtype=torch.float32).as_subclass(_MulSpyTensor)
        orig_1 = spy_p1.grad.clone()
        orig_2 = spy_p2.grad.clone()

        total_norm_clipped = veomni_clip_mod.clip_grad_norm(model, max_norm=1.0, norm_type=2.0)
        expected_norm = (192.0) ** 0.5
        assert abs(float(total_norm_clipped.item()) - expected_norm) / expected_norm < 1e-6
        assert _MulSpyTensor.mul_calls == 2, "Clipped CPU grads must scale in-place"
        expected_coef = torch.tensor(1.0 / (float(total_norm_clipped.item()) + 1e-6), dtype=torch.float32)
        assert torch.equal(spy_p1.grad, orig_1 * expected_coef)
        assert torch.equal(spy_p2.grad, orig_2 * expected_coef)
        assert torch.get_num_threads() == 1

        # 4. Non-finite gradient detection preserves error_if_nonfinite=True semantics.
        spy_p1.grad = torch.full((128,), float("nan"), dtype=torch.float32)
        with pytest.raises(RuntimeError, match="non-finite"):
            veomni_clip_mod.clip_grad_norm(model, max_norm=1.0, norm_type=2.0, error_if_nonfinite=True)

        # 5. ExtraParallel FSDP2 path also uses fast MKL dot, skips mul_(1.0), and drains async acc.
        _MulSpyTensor.mul_calls = 0
        ep_p = nn.Parameter(torch.zeros((32,), dtype=torch.float32))
        dense_p = nn.Parameter(torch.zeros((32,), dtype=torch.float32))
        ep_p.grad = torch.full((32,), 0.01, dtype=torch.float32).as_subclass(_MulSpyTensor)
        dense_p.grad = torch.full((32,), 0.01, dtype=torch.float32).as_subclass(_MulSpyTensor)
        ep_model = SimpleNamespace(
            _extra_parallel_param_groups={"ep": [ep_p], "non_extra_parallel": [dense_p]},
        )
        ep_ps = SimpleNamespace(
            dp_mode="fsdp2",
            dp_replicate_enabled=False,
            fsdp_group=None,
            extra_parallel_names=("ep",),
            extra_parallel_enabled=lambda _p: False,
            extra_parallel_group=lambda _p: None,
            extra_parallel_fsdp_device_mesh={"ep": None},
            extra_parallel_flat_group=lambda _p: None,
        )
        monkeypatch.setattr(veomni_clip_mod, "get_parallel_state", lambda: ep_ps)

        acc = _AsyncCpuGradAccumulator(pool_size=3, queue_maxsize=2, pin_memory=False, num_threads=2)
        try:
            monkeypatch.setattr(offload_opt, "_GLOBAL_ACC", acc)
            monkeypatch.setattr(offload_opt, "_GLOBAL_ACC_PID", os.getpid())
            gate = threading.Event()
            # Enqueue +0.02 into dense_p.grad so drained value is 0.03 per element.
            acc.enqueue(
                torch.full((32,), 0.02, dtype=torch.float32),
                [(dense_p.grad, 0, (32,), (1,))],
                record_event_fn=lambda: _FakeEvent(gate=gate),
            )
            threading.Timer(0.03, gate.set).start()

            ep_norm = veomni_clip_mod.clip_grad_norm(ep_model, max_norm=1.0, norm_type=2.0)
            expected_ep_norm = (32 * (0.01**2 + 0.03**2)) ** 0.5
            assert abs(float(ep_norm.item()) - expected_ep_norm) / expected_ep_norm < 1e-5
            assert _MulSpyTensor.mul_calls == 0
        finally:
            acc.shutdown()
    finally:
        torch.set_num_threads(orig_threads)


@pytest.mark.trainer
@pytest.mark.contract
def test_compat_build_optimizer_and_finalize_backward_drain(monkeypatch) -> None:
    """Verify compat._build_optimizer enables fused CPU AdamW on offload and finalize_backward drains."""
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg

    install_veomni_verl_compat()
    from verl.workers.engine.veomni import transformer_impl as veomni_ti

    # 1. FSDPParamGroup.finalize_backward wrapper drains pending async CPU grad acc.
    acc = _AsyncCpuGradAccumulator(pool_size=3, queue_maxsize=2, pin_memory=False, num_threads=2)
    try:
        monkeypatch.setattr(offload_opt, "_GLOBAL_ACC", acc)
        monkeypatch.setattr(offload_opt, "_GLOBAL_ACC_PID", os.getpid())
        dst = torch.zeros((16,), dtype=torch.float32)
        gate = threading.Event()
        acc.enqueue(
            torch.full((16,), 5.0, dtype=torch.float32),
            [(dst, 0, (16,), (1,))],
            record_event_fn=lambda: _FakeEvent(gate=gate),
        )
        threading.Timer(0.03, gate.set).start()

        fake_group = SimpleNamespace(
            comm_ctx=SimpleNamespace(_last_post_reduce_events={}),
            device_handle=SimpleNamespace(current_stream=lambda: _FakeStream()),
            _post_reduce_event=None,
            _all_reduce_state=None,
            fsdp_params=[],
            _all_gather_result=None,
            _post_forward_indices=[],
        )
        fpg.FSDPParamGroup.finalize_backward(fake_group)
        assert torch.equal(dst, torch.full((16,), 5.0, dtype=torch.float32))
    finally:
        acc.shutdown()

    # 2. VeOmniEngine._build_optimizer switches CPU AdamW to fused=True, foreach=False when
    #    enable_fsdp_offload=True and leaves enable_fsdp_offload=False untouched.
    build_fn = veomni_ti.VeOmniEngine._build_optimizer
    assert getattr(build_fn, "_veomni_override_opt_patched", False)

    p_on = nn.Parameter(torch.zeros((8,), dtype=torch.float32))
    p_off = nn.Parameter(torch.zeros((8,), dtype=torch.float32))
    monkeypatch.setattr(
        veomni_ti,
        "build_optimizer",
        lambda mod, **_kw: torch.optim.AdamW(mod.parameters(), lr=1e-3, foreach=True),
    )

    class _WrapMod(nn.Module):
        def __init__(self, p: nn.Parameter) -> None:
            super().__init__()
            self.w = p

    fake_engine_on = SimpleNamespace(
        optimizer_config=SimpleNamespace(
            optimizer="adamw",
            lr=1e-3,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            override_optimizer_config=None,
        ),
        engine_config=SimpleNamespace(enable_fsdp_offload=True),
        data_parallel_mode="fsdp2",
    )
    opt_on = build_fn(fake_engine_on, _WrapMod(p_on))
    assert opt_on.param_groups[0]["fused"] is True
    assert opt_on.param_groups[0]["foreach"] is False

    fake_engine_off = SimpleNamespace(
        optimizer_config=fake_engine_on.optimizer_config,
        engine_config=SimpleNamespace(enable_fsdp_offload=False),
        data_parallel_mode="fsdp2",
    )
    opt_off = build_fn(fake_engine_off, _WrapMod(p_off))
    assert opt_off.param_groups[0]["foreach"] is True
    assert opt_off.param_groups[0]["fused"] in (False, None)


@pytest.mark.trainer
@pytest.mark.contract
def test_compat_build_optimizer_with_overrides_fused_and_eps(monkeypatch) -> None:
    """Verify _build_optimizer_with_overrides accepts VeRL 0.10.0 build_optimizer kwargs (fused, eps) and uses setdefault."""
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat

    install_veomni_verl_compat()
    from verl.workers.engine.veomni import transformer_impl as veomni_ti

    build_fn = veomni_ti.VeOmniEngine._build_optimizer
    assert getattr(build_fn, "_veomni_override_opt_patched", False)

    recorded_kwargs: list[dict] = []

    def _spy_build_optimizer(mod, **kwargs):
        recorded_kwargs.append(dict(kwargs))
        return torch.optim.AdamW(
            mod.parameters(),
            lr=kwargs.get("lr", 1e-3),
            eps=kwargs.get("eps", 1e-8),
            fused=bool(kwargs.get("fused", False)),
        )

    monkeypatch.setattr(veomni_ti, "build_optimizer", _spy_build_optimizer)

    class _WrapMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros((8,), dtype=torch.float32))

    # 1. Explicit {"fused": False, "eps": 1e-8} must NOT raise ValueError and must preserve fused=False under offload.
    engine_override_offload = SimpleNamespace(
        optimizer_config=SimpleNamespace(
            optimizer="adamw",
            lr=1e-3,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            override_optimizer_config={"fused": False, "eps": 1e-8},
        ),
        engine_config=SimpleNamespace(enable_fsdp_offload=True),
        data_parallel_mode="fsdp2",
    )
    build_fn(engine_override_offload, _WrapMod())
    assert recorded_kwargs[-1]["fused"] is False
    assert recorded_kwargs[-1]["eps"] == 1e-8
    assert "optimizer_config" not in recorded_kwargs[-1]

    # 2. Override without fused under enable_fsdp_offload=True defaults fused=True via setdefault.
    engine_eps_only_offload = SimpleNamespace(
        optimizer_config=SimpleNamespace(
            optimizer="adamw",
            lr=1e-3,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            override_optimizer_config={"eps": 1e-6},
        ),
        engine_config=SimpleNamespace(enable_fsdp_offload=True),
        data_parallel_mode="fsdp2",
    )
    build_fn(engine_eps_only_offload, _WrapMod())
    assert recorded_kwargs[-1]["fused"] is True
    assert recorded_kwargs[-1]["eps"] == 1e-6

    # 3. Mixed build_optimizer kwargs + OptimizerConfig fields forward both cleanly.
    engine_mixed = SimpleNamespace(
        optimizer_config=SimpleNamespace(
            optimizer="adamw",
            lr=1e-3,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            override_optimizer_config={"fused": False, "eps": 1e-7, "state_offload": "cpu"},
        ),
        engine_config=SimpleNamespace(enable_fsdp_offload=False),
        data_parallel_mode="fsdp2",
    )
    build_fn(engine_mixed, _WrapMod())
    assert recorded_kwargs[-1]["fused"] is False
    assert recorded_kwargs[-1]["eps"] == 1e-7
    assert recorded_kwargs[-1]["optimizer_config"].state_offload == "cpu"

    # 4. Truly unknown keys still fail closed with ValueError.
    engine_bad = SimpleNamespace(
        optimizer_config=SimpleNamespace(
            optimizer="adamw",
            lr=1e-3,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            override_optimizer_config={"fused": False, "not_a_real_key": 1},
        ),
        engine_config=SimpleNamespace(enable_fsdp_offload=False),
        data_parallel_mode="fsdp2",
    )
    with pytest.raises(ValueError, match="not_a_real_key"):
        build_fn(engine_bad, _WrapMod())


@pytest.mark.trainer
@pytest.mark.contract
def test_tempered_logprobs_chunked_bounds_chunks_preserves_bf16_and_grad() -> None:
    """Verify _tempered_logprobs_chunked chunks rows, preserves BF16 rounding, and propagates gradients."""
    from invariant_kernel.integrations.transformers._invariant_logprob_base import (
        _tempered_logprobs_chunked,
    )

    seen_chunks: list[tuple[tuple[int, ...], torch.dtype]] = []

    class _RecordingLogprobs(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            seen_chunks.append((tuple(logits.shape), logits.dtype))
            ctx.save_for_backward(logits, labels)
            lp = torch.log_softmax(logits.float(), dim=-1)
            return lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            logits, labels = ctx.saved_tensors
            probs = torch.softmax(logits.float(), dim=-1)
            grad = -probs * grad_output.unsqueeze(-1)
            grad.scatter_add_(1, labels.unsqueeze(-1), grad_output.unsqueeze(-1))
            return grad.to(logits.dtype), None

    torch.manual_seed(0)
    logits = torch.randn((5, 16), dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 16, (5,), dtype=torch.int64)
    # Row 0 has temp < 1e-5 (must remain unscaled), others non-unit.
    temps = torch.tensor([0.0, 0.7, 1.3, 0.5, 2.0], dtype=torch.float32)

    out = _tempered_logprobs_chunked(
        logits,
        labels,
        temps,
        vocab_size=16,
        autograd_cls=_RecordingLogprobs,
        chunk_size=2,
    )
    assert out.shape == (5,)
    assert out.dtype == torch.float32
    # 5 rows chunked by 2 -> chunks of (2, 16), (2, 16), (1, 16), all in BF16.
    assert seen_chunks == [
        ((2, 16), torch.bfloat16),
        ((2, 16), torch.bfloat16),
        ((1, 16), torch.bfloat16),
    ]
    # Exact BF16-rounded reference matching vLLM 0.35.0 _temperature_kernel.
    safe_t = torch.where(temps < 1e-5, 1.0, temps)
    expected_scaled = (logits.detach().float() / safe_t.unsqueeze(-1)).to(torch.bfloat16)
    expected_out = torch.log_softmax(expected_scaled.float(), dim=-1).gather(
        -1, labels.unsqueeze(-1)
    ).squeeze(-1)
    assert torch.equal(out.detach(), expected_out)

    # Backward passes cleanly through checkpointed chunks.
    out.sum().backward()
    assert logits.grad is not None
    assert logits.grad.dtype == torch.bfloat16
    assert torch.isfinite(logits.grad).all()


@pytest.mark.trainer
@pytest.mark.contract
def test_install_fsdp2_cpu_offload_opt_idempotent_and_compat_integration() -> None:
    """Master installer is idempotent, wires compat/glm5, and leaves zero double-wrapping."""
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
        release_async_cpu_grad_acc_buffers,
    )
    from torch.distributed.checkpoint import state_dict as dcp_sd
    from torch.distributed.fsdp._fully_shard import (
        _fsdp_collectives as fc,
        _fsdp_param_group as fpg,
    )
    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")

    first = install_fsdp2_cpu_offload_opt()
    assert all(first.values()), f"Expected all patches active: {first}"

    snap = (
        fc.foreach_reduce,
        fpg.foreach_reduce,
        fpg.FSDPParamGroup.finalize_backward,
        fpg.FSDPParamGroup.pre_forward,
        fpg.FSDPParamGroup.unshard,
        fpg.FSDPParamGroup._to_sharded,
        dcp_sd._init_optim_state,
        torch.nn.utils.get_total_norm,
        torch.nn.utils.clip_grads_with_norm_,
        torch.nn.utils.clip_grad._clip_grads_with_norm_,
        veomni_clip_mod._local_pth_sum,
        veomni_clip_mod._local_max,
    )

    second = install_fsdp2_cpu_offload_opt()
    assert second == first
    assert (
        fc.foreach_reduce,
        fpg.foreach_reduce,
        fpg.FSDPParamGroup.finalize_backward,
        fpg.FSDPParamGroup.pre_forward,
        fpg.FSDPParamGroup.unshard,
        fpg.FSDPParamGroup._to_sharded,
        dcp_sd._init_optim_state,
        torch.nn.utils.get_total_norm,
        torch.nn.utils.clip_grads_with_norm_,
        torch.nn.utils.clip_grad._clip_grads_with_norm_,
        veomni_clip_mod._local_pth_sum,
        veomni_clip_mod._local_max,
    ) == snap

    # Verify compat installs cleanly and configure_cpu_offload_adamw upgrades CPU AdamW.
    compat_status = install_veomni_verl_compat()
    assert compat_status["fsdp2_cpu_offload_opt_installed"] is True

    p = nn.Parameter(torch.zeros((8,), dtype=torch.float32))
    opt = torch.optim.AdamW([p], lr=1e-3, foreach=True)
    assert configure_cpu_offload_adamw(opt)["foreach_disabled"] == 1
    assert opt.param_groups[0]["fused"] is True
    assert opt.param_groups[0]["foreach"] is False

    # Drain & release on clean state are fast no-ops.
    drain_async_cpu_grad_acc()
    release_async_cpu_grad_acc_buffers()


def test_configure_cpu_offload_adamw_preserves_bound_method_for_lr_scheduler() -> None:
    """opt.step / opt.zero_grad stay bound methods so PyTorch LRScheduler.__init__ succeeds."""
    from torch.optim.lr_scheduler import LambdaLR

    p = torch.nn.Parameter(torch.ones(16, dtype=torch.float32))
    opt = torch.optim.AdamW([p], lr=1e-2, foreach=True)
    summary = configure_cpu_offload_adamw(opt)
    assert summary["optimizers_wrapped"] == 1
    assert hasattr(opt.step, "__func__")
    assert hasattr(opt.zero_grad, "__func__")

    # PyTorch LRScheduler.__init__ calls patch_track_step_called(opt) -> opt.step.__func__.
    sched = LambdaLR(opt, lr_lambda=lambda step: 1.0)

    # Idempotent re-wrap must not double-wrap or break LRScheduler tracking.
    summary2 = configure_cpu_offload_adamw(opt)
    assert summary2["optimizers_wrapped"] == 0

    p.grad = torch.full_like(p, 0.5)
    before = p.detach().clone()
    opt.step()
    sched.step()
    assert not torch.equal(p.detach(), before)
    opt.zero_grad()
    assert p.grad is None


def test_release_async_cpu_grad_acc_buffers_frees_pooled_host_buffers() -> None:
    """release_async_cpu_grad_acc_buffers drains pending work and drops pooled FP32 buffers."""
    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
        get_async_cpu_grad_accumulator,
        release_async_cpu_grad_acc_buffers,
    )

    acc = get_async_cpu_grad_accumulator(create=True)
    assert acc is not None
    acc._free_buffers[0] = torch.empty((1024,), dtype=torch.float32)
    assert any(buf is not None for buf in acc._free_buffers)
    assert release_async_cpu_grad_acc_buffers() is True
    assert all(buf is None for buf in acc._free_buffers)


# ---------------------------------------------------------------------------
# Component A.2 — GPU-NUMA Socket Affinity, Pipelined Thread Budget & THP Init
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_gpu_numa_affinity_sysfs_detection_and_safety_guards(tmp_path, monkeypatch) -> None:
    """Verify PCIe->NUMA physical-core affinity resolution and all launcher/user safety guards."""
    # 1. cpulist parser edge cases.
    assert offload_opt._parse_cpu_list("0-3,8-9,12") == (0, 1, 2, 3, 8, 9, 12)
    assert offload_opt._parse_cpu_list("  5 , 1-2 , bad , 7-4 ") == (1, 2, 5)
    assert offload_opt._parse_cpu_list("") == ()

    # 2. Pipelined thread budget leaves physical cores free for GPU autograd/NCCL.
    monkeypatch.setattr(offload_opt, "_detect_physical_cpu_cores", lambda: 108)
    assert optimal_pipelined_cpu_adamw_threads(local_world_size=8) == 8
    assert optimal_pipelined_cpu_adamw_threads(local_world_size=4) == 18
    monkeypatch.setattr(offload_opt, "_detect_physical_cpu_cores", lambda: 16)
    assert optimal_pipelined_cpu_adamw_threads(local_world_size=8) == 2
    assert optimal_pipelined_cpu_adamw_threads(local_world_size=4) == 4
    monkeypatch.setattr(offload_opt, "_detect_physical_cpu_cores", lambda: 108)

    # 3. Synthetic dual-socket sysfs:
    #    node0: phys 0-3 + SMT 8-11 (PCI 0000:8f:00.0)
    #    node1: phys 4-7 + SMT 12-15 (PCI 0000:c4:00.0)
    node_root = tmp_path / "node"
    (node_root / "node0").mkdir(parents=True)
    (node_root / "node1").mkdir(parents=True)
    (node_root / "node0" / "cpulist").write_text("0-3,8-11\n", encoding="utf-8")
    (node_root / "node1" / "cpulist").write_text("4-7,12-15\n", encoding="utf-8")

    cpu_root = tmp_path / "cpu"
    for sock, phys_ids, smt_ids in (
        (0, range(0, 4), range(8, 12)),
        (1, range(4, 8), range(12, 16)),
    ):
        for core_idx, (p_id, s_id) in enumerate(zip(phys_ids, smt_ids)):
            for cid in (p_id, s_id):
                topo = cpu_root / f"cpu{cid}" / "topology"
                topo.mkdir(parents=True)
                (topo / "physical_package_id").write_text(f"{sock}\n", encoding="utf-8")
                (topo / "core_id").write_text(f"{core_idx}\n", encoding="utf-8")

    pci_root = tmp_path / "pci"
    for bdf, nid in (("0000:8f:00.0", 0), ("0000:c4:00.0", 1)):
        pdir = pci_root / bdf
        pdir.mkdir(parents=True)
        (pdir / "numa_node").write_text(f"{nid}\n", encoding="utf-8")

    fake_props = {
        0: SimpleNamespace(pci_domain_id=0, pci_bus_id=0x8F, pci_device_id=0),
        4: SimpleNamespace(pci_domain_id=0, pci_bus_id=0xC4, pci_device_id=0),
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: fake_props[idx])
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(offload_opt, "_INITIAL_AFFINITY", frozenset(range(16)))
    monkeypatch.setattr(offload_opt, "_INITIAL_AFFINITY_PID", os.getpid())

    # GPU 0 -> node0 physical cores (0..3), excluding SMT (8..11).
    n0, c0 = offload_opt._resolve_gpu_numa_cpu_affinity(
        sysfs_node_root=str(node_root),
        sysfs_cpu_root=str(cpu_root),
        sysfs_pci_root=str(pci_root),
    )
    assert n0 == 0
    assert c0 == (0, 1, 2, 3)

    # GPU 4 -> node1 physical cores (4..7), excluding SMT (12..15).
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 4)
    n1, c1 = offload_opt._resolve_gpu_numa_cpu_affinity(
        sysfs_node_root=str(node_root),
        sysfs_cpu_root=str(cpu_root),
        sysfs_pci_root=str(pci_root),
    )
    assert n1 == 1
    assert c1 == (4, 5, 6, 7)

    # Guard 1: Multi-GPU parent launcher (dist not init, device_count == 8) -> NEVER pinned.
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    assert offload_opt._resolve_gpu_numa_cpu_affinity(
        sysfs_node_root=str(node_root),
        sysfs_cpu_root=str(cpu_root),
        sysfs_pci_root=str(pci_root),
    ) == (None, ())

    # Guard 2: Ray single-GPU actor before dist.init (device_count == 1, 8 host GPUs) -> pinned!
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(offload_opt, "_detect_host_nvidia_gpus", lambda: 8)
    fake_props[0] = SimpleNamespace(pci_domain_id=0, pci_bus_id=0xC4, pci_device_id=0)
    nr, cr = offload_opt._resolve_gpu_numa_cpu_affinity(
        sysfs_node_root=str(node_root),
        sysfs_cpu_root=str(cpu_root),
        sysfs_pci_root=str(pci_root),
    )
    assert nr == 1
    assert cr == (4, 5, 6, 7)

    # Guard 3: Standalone 1-GPU job on 2-socket host (local_world_size == 1) -> NEVER halves BW.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    assert offload_opt._resolve_gpu_numa_cpu_affinity(
        local_world_size=1,
        sysfs_node_root=str(node_root),
        sysfs_cpu_root=str(cpu_root),
        sysfs_pci_root=str(pci_root),
    ) == (None, ())

    # Guard 4: Respect explicit external single-node numactl / taskset pinning.
    monkeypatch.setattr(offload_opt, "_INITIAL_AFFINITY", frozenset(range(0, 4)))
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    n_ext, c_ext = offload_opt._resolve_gpu_numa_cpu_affinity(
        sysfs_node_root=str(node_root),
        sysfs_cpu_root=str(cpu_root),
        sysfs_pci_root=str(pci_root),
    )
    assert n_ext == 1
    assert c_ext == ()

    # Guard 5: apply_gpu_numa_affinity updates main thread + sibling TIDs in /proc/self/task.
    calls: list[tuple[int, set[int]]] = []
    monkeypatch.setattr(
        offload_opt,
        "_resolve_gpu_numa_cpu_affinity",
        lambda **_kw: (1, (4, 5, 6, 7)),
    )
    monkeypatch.setattr(os, "sched_setaffinity", lambda tid, mask: calls.append((tid, set(mask))))
    monkeypatch.setattr(os.path, "isdir", lambda p: p == "/proc/self/task")
    monkeypatch.setattr(os, "listdir", lambda _p: ["1001", "1002", "1003"])
    monkeypatch.setattr(threading, "get_native_id", lambda: 1001)
    res = apply_gpu_numa_affinity(all_threads=True)
    assert res["applied"] is True
    assert res["numa_node"] == 1
    assert res["cpus"] == (4, 5, 6, 7)
    assert res["threads_updated"] == 3
    assert calls == [
        (0, {4, 5, 6, 7}),
        (1002, {4, 5, 6, 7}),
        (1003, {4, 5, 6, 7}),
    ]
    # Cached worker-thread fast path binds current thread without re-resolving sysfs.
    calls.clear()
    assert offload_opt._apply_cached_numa_affinity_current_thread() is True
    assert calls == [(0, {4, 5, 6, 7})]


@pytest.mark.trainer
@pytest.mark.contract
def test_madvise_hugepage_state_init_bit_exact_and_dtensor_spec(monkeypatch) -> None:
    """THP state init hints >=2MiB tensors, skips small ones, and matches zeros_like + AdamW 0-ULP."""
    madvise_calls: list[int] = []
    real_madvise = offload_opt._madvise_hugepage

    def _spy_madvise(t: torch.Tensor) -> bool:
        madvise_calls.append(int(t.numel() * t.element_size()))
        return real_madvise(t)

    monkeypatch.setattr(offload_opt, "_madvise_hugepage", _spy_madvise)

    # 1. Plain CPU tensor >= 2 MiB + small < 2 MiB: verify bit-exact parity vs stock AdamW.
    gen = torch.Generator().manual_seed(31415)
    w_big = torch.randn((512, 1024), generator=gen, dtype=torch.float32)  # 2 MiB exactly
    g_big = torch.randn((512, 1024), generator=gen, dtype=torch.float32)
    w_small = torch.randn((64,), generator=gen, dtype=torch.float32)
    g_small = torch.randn((64,), generator=gen, dtype=torch.float32)

    p_ref_b = nn.Parameter(w_big.clone())
    p_ref_s = nn.Parameter(w_small.clone())
    p_ref_b.grad = g_big.clone()
    p_ref_s.grad = g_small.clone()
    opt_ref = torch.optim.AdamW([p_ref_b, p_ref_s], lr=1e-3, weight_decay=0.01, fused=True, foreach=False)
    opt_ref.step()

    p_got_b = nn.Parameter(w_big.clone())
    p_got_s = nn.Parameter(w_small.clone())
    p_got_b.grad = g_big.clone()
    p_got_s.grad = g_small.clone()
    opt_got = torch.optim.AdamW([p_got_b, p_got_s], lr=1e-3, weight_decay=0.01, foreach=True)
    configure_cpu_offload_adamw(opt_got)
    opt_got.step()

    assert torch.equal(p_got_b.detach(), p_ref_b.detach())
    assert torch.equal(p_got_s.detach(), p_ref_s.detach())
    assert torch.equal(opt_got.state[p_got_b]["exp_avg"], opt_ref.state[p_ref_b]["exp_avg"])
    assert torch.equal(opt_got.state[p_got_b]["exp_avg_sq"], opt_ref.state[p_ref_b]["exp_avg_sq"])
    assert any(sz >= 2 * 1024 * 1024 for sz in madvise_calls)
    # Small tensors return False from real _madvise_hugepage without error.
    assert real_madvise(torch.empty((128,), dtype=torch.float32)) is False

    # 2. DTensor state init preserves exact DTensor _spec, shape, stride, and zero bits.
    port = _free_port()
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        mesh = init_device_mesh("cpu", (1,))
        dt_p = nn.Parameter(DTensor.from_local(torch.ones((16, 8), dtype=torch.float32), mesh, [Shard(0)]))
        z_ref = torch.zeros_like(dt_p, memory_format=torch.preserve_format)
        z_got = offload_opt._alloc_zero_state_like_with_hugepage(dt_p)
        assert isinstance(z_got, DTensor)
        assert z_got._spec == z_ref._spec
        assert z_got.shape == z_ref.shape
        assert z_got.stride() == z_ref.stride()
        assert torch.equal(z_got._local_tensor, z_ref._local_tensor)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Component B.2 — Exact 0-ULP Forward-Order Cross-Step Pipelined CPU AdamW
#                 & Zero-DRAM-Writeback Deferred Gradient Clipping
# ---------------------------------------------------------------------------


class _MockFsdpParamGroup:
    """Minimal FSDPParamGroup mock invoking the REAL patched FSDPParamGroup hooks on CPU."""

    def __init__(
        self,
        name: str,
        params: list[torch.nn.Parameter],
        *,
        offload_to_cpu: bool = True,
        reshard_after_backward: bool = True,
    ) -> None:
        from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

        self.name = name
        self.fsdp_params = [
            SimpleNamespace(
                offload_to_cpu=offload_to_cpu,
                sharded_param=p,
                unsharded_param=p,
                _restore_spmd_types=lambda *_a, **_kw: None,
            )
            for p in params
        ]
        self.reshard_after_backward = reshard_after_backward
        self._training_state = TrainingState.IDLE
        self._all_gather_result = None
        self.is_unsharded = True
        self.is_sharded = True
        self.unshard_async_op = False
        self.unshard_calls = 0

    def _with_fqn(self, label: str) -> str:
        return f"{label}({self.name})"

    def unshard(self, async_op: bool = False) -> None:
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg

        self.unshard_calls += 1
        fpg.FSDPParamGroup.unshard(self, async_op)

    def wait_for_unshard(self) -> None:
        pass

    def _register_post_backward_hook(self, args, kwargs):
        return args, kwargs

    def run_pre_forward(self) -> None:
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg
        from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

        self._training_state = TrainingState.IDLE
        fpg.FSDPParamGroup.pre_forward(self, None, (), {})
        self._training_state = TrainingState.IDLE

    def run_to_sharded(self) -> None:
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg

        fpg.FSDPParamGroup._to_sharded(self)


@pytest.mark.trainer
@pytest.mark.contract
def test_forward_pipelined_cpu_adamw_multi_mb_clip_lr_scheduler_0ulp_parity(monkeypatch) -> None:
    """0-ULP parity across M=3 multi-MB accum + clip (<1 & >=1) + LRScheduler + DTensor + MultiOpt."""
    import warnings
    from torch.optim.lr_scheduler import LambdaLR

    install_fsdp2_cpu_offload_opt()
    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
    monkeypatch.setattr(veomni_clip_mod, "get_device_type", lambda: "cpu")
    # Shrink chunk bytes during test so medium tensors still span multiple chunks!
    monkeypatch.setattr(offload_opt, "_CLIP_CHUNK_BYTES", 256)

    port = _free_port()
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    orig_threads = torch.get_num_threads()
    exec_ref = None
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        torch.set_num_threads(1)
        offload_opt._get_fsdp_forward_tracker().reset()
        mesh = init_device_mesh("cpu", (1,))
        gen = torch.Generator().manual_seed(20261204)

        def _make_dt(t: torch.Tensor) -> DTensor:
            return DTensor.from_local(t, mesh, [Shard(0)])

        # Cover FP32 multi-chunk (>256B), +1 prime tail, non-contiguous (.t()), BF16, amsgrad, maximize.
        w_embed = torch.randn((19, 17), generator=gen, dtype=torch.float32)  # 323 elems -> >5 chunks
        w_l0_dn = torch.randn((16, 16), generator=gen, dtype=torch.float32).t()  # non-contiguous
        w_l0_ep = torch.randn((12, 16), generator=gen, dtype=torch.float32)
        w_l1_dn = torch.randn((16, 12), generator=gen, dtype=torch.bfloat16)
        w_l1_ep = torch.randn((11, 13), generator=gen, dtype=torch.float32)

        # Reference stock fused AdamW + stock clip_grad_norm_ + LambdaLR
        r_embed = nn.Parameter(_make_dt(w_embed.clone()))
        r_l0_dn = nn.Parameter(_make_dt(w_l0_dn.clone()))
        r_l0_ep = nn.Parameter(_make_dt(w_l0_ep.clone()))
        r_l1_dn = nn.Parameter(_make_dt(w_l1_dn.clone()))
        r_l1_ep = nn.Parameter(_make_dt(w_l1_ep.clone()))

        r_opt_ep = torch.optim.AdamW(
            [r_l1_ep, r_l0_ep], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.01, fused=True, foreach=False
        )
        r_opt_dn = torch.optim.AdamW(
            [r_l1_dn, r_embed, r_l0_dn],
            lr=5e-3,
            betas=(0.85, 0.99),
            weight_decay=0.02,
            amsgrad=True,
            maximize=True,
            fused=True,
            foreach=False,
        )
        r_sched_ep = LambdaLR(r_opt_ep, lr_lambda=lambda s: 1.0 / (s + 1))
        r_sched_dn = LambdaLR(r_opt_dn, lr_lambda=lambda s: 0.7 ** s)

        # Forward-pipelined MultiOptimizer (deliberately scrambled registration order!)
        p_embed = nn.Parameter(_make_dt(w_embed.clone()))
        p_l0_dn = nn.Parameter(_make_dt(w_l0_dn.clone()))
        p_l0_ep = nn.Parameter(_make_dt(w_l0_ep.clone()))
        p_l1_dn = nn.Parameter(_make_dt(w_l1_dn.clone()))
        p_l1_ep = nn.Parameter(_make_dt(w_l1_ep.clone()))

        p_opt_ep = torch.optim.AdamW(
            [p_l1_ep, p_l0_ep], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.01, foreach=True
        )
        p_opt_dn = torch.optim.AdamW(
            [p_l1_dn, p_embed, p_l0_dn],
            lr=5e-3,
            betas=(0.85, 0.99),
            weight_decay=0.02,
            amsgrad=True,
            maximize=True,
            foreach=True,
        )
        multi = SimpleNamespace(
            optimizers_dict={"ep": p_opt_ep, "non_extra_parallel": p_opt_dn},
            step=lambda: [o.step() for o in (p_opt_ep, p_opt_dn)],
            zero_grad=lambda set_to_none=True: [
                o.zero_grad(set_to_none=set_to_none) for o in (p_opt_ep, p_opt_dn)
            ],
        )
        summary = configure_cpu_offload_adamw(multi, forward_pipelined_step=True)
        assert summary["forward_pipelined_leaves"] == 2
        exec_ref = multi._cpu_offload_fwd_pipelined_executor
        assert isinstance(exec_ref, _ForwardPipelinedCpuAdamWExecutor)
        exec_ref._num_threads = 2

        p_sched_ep = LambdaLR(p_opt_ep, lr_lambda=lambda s: 1.0 / (s + 1))
        p_sched_dn = LambdaLR(p_opt_dn, lr_lambda=lambda s: 0.7 ** s)

        # Simulated FSDPParamGroups in true forward order: embed -> L0_dn -> L0_ep -> L1_dn -> L1_ep
        g_embed = _MockFsdpParamGroup("embed", [p_embed])
        g_l0_dn = _MockFsdpParamGroup("l0_dn", [p_l0_dn])
        g_l0_ep = _MockFsdpParamGroup("l0_ep", [p_l0_ep])
        g_l1_dn = _MockFsdpParamGroup("l1_dn", [p_l1_dn])
        g_l1_ep = _MockFsdpParamGroup("l1_ep", [p_l1_ep])
        fwd_groups = [g_embed, g_l0_dn, g_l0_ep, g_l1_dn, g_l1_ep]

        fake_ps = SimpleNamespace(dp_mode="fsdp2", dp_replicate_enabled=False, fsdp_group=None)
        monkeypatch.setattr(veomni_clip_mod, "get_parallel_state", lambda: fake_ps)

        ref_params = [r_embed, r_l0_dn, r_l0_ep, r_l1_dn, r_l1_ep]
        pipe_params = [p_embed, p_l0_dn, p_l0_ep, p_l1_dn, p_l1_ep]

        class _FakeModel(nn.Module):
            def __init__(self, ps: list[nn.Parameter]) -> None:
                super().__init__()
                self._fsdp_cpu_offload_enabled = True
                for i, param in enumerate(ps):
                    setattr(self, f"p{i}", param)

        ref_model = _FakeModel(ref_params)
        pipe_model = _FakeModel(pipe_params)

        # Gate worker during step 0..3 so LRScheduler.step() + zero_grad() execute while worker is in-flight!
        for step_idx, (grad_scale, max_norm) in enumerate(
            [
                (10.0, 1.0),   # Step 0: clipped (clip_coef < 1.0)
                (0.005, 1.0),  # Step 1: unclipped (clip_coef >= 1.0)
                (8.0, 0.5),    # Step 2: clipped (clip_coef < 1.0)
                (0.002, 1.0),  # Step 3: unclipped (clip_coef >= 1.0)
            ]
        ):
            # Step t Forward: per-group pre_forward waits ONLY for its own Step t-1 AdamW!
            for grp in fwd_groups:
                grp.run_pre_forward()

            # Simulate M=3 microbatch gradient accumulation (strictly identical FP32/BF16 sums).
            for mb in range(3):
                for rp, pp in zip(ref_params, pipe_params):
                    g_loc = torch.randn(
                        rp._local_tensor.shape, generator=gen, dtype=rp._local_tensor.dtype
                    )
                    if not rp._local_tensor.is_contiguous():
                        g_loc = g_loc.t().clone().t()
                    g_loc = g_loc * grad_scale
                    if mb == 0:
                        rp.grad = _make_dt(g_loc.clone())
                        pp.grad = _make_dt(g_loc.clone())
                    else:
                        rp.grad._local_tensor.add_(g_loc)
                        pp.grad._local_tensor.add_(g_loc)

            # Reference: clip_grad_norm + AdamW + LRScheduler + zero_grad
            ref_norm = veomni_clip_mod.clip_grad_norm(ref_model, max_norm=max_norm, norm_type=2.0)
            r_opt_ep.step()
            r_opt_dn.step()
            r_sched_ep.step()
            r_sched_dn.step()
            r_opt_ep.zero_grad(set_to_none=True)
            r_opt_dn.zero_grad(set_to_none=True)

            # Forward-pipelined + deferred clip: gate unit 0 so worker is still running when
            # LRScheduler.step() and zero_grad() execute immediately after multi.step()!
            gate = threading.Event()
            exec_ref._on_unit_start_hook = lambda _gid, g=gate: g.wait(timeout=5.0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with deferred_cpu_grad_clip(multi):
                    pipe_norm = veomni_clip_mod.clip_grad_norm(
                        pipe_model, max_norm=max_norm, norm_type=2.0
                    )
                    assert torch.equal(pipe_norm, ref_norm)
                    multi.step()
                # Detached immediately on opt.step() return!
                assert all(pp.grad is None for pp in pipe_params)
                # Mutate LRs via LRScheduler while worker is STILL blocked on gate!
                p_sched_ep.step()
                p_sched_dn.step()
                # zero_grad right after opt.step() MUST NOT block on gate!
                t_zg0 = time.perf_counter()
                multi.zero_grad(set_to_none=True)
                assert (time.perf_counter() - t_zg0) < 0.5
            # Zero spurious "Detected call of lr_scheduler.step() before optimizer.step()" warnings!
            sched_warns = [w for w in caught if "lr_scheduler.step()" in str(w.message)]
            assert not sched_warns, f"Unexpected LRScheduler warnings: {sched_warns}"

            # Release worker; next step's pre_forward (or final drain) synchronizes per group.
            gate.set()

            if step_idx == 3:
                drain_forward_pipelined_cpu_adamw(multi)
            else:
                # Let Step t+1's pre_forward synchronize every group cleanly before we verify bits!
                for grp in fwd_groups:
                    grp.run_pre_forward()

            for idx, (rp, pp, r_o, p_o) in enumerate(
                (
                    (r_embed, p_embed, r_opt_dn, p_opt_dn),
                    (r_l0_dn, p_l0_dn, r_opt_dn, p_opt_dn),
                    (r_l0_ep, p_l0_ep, r_opt_ep, p_opt_ep),
                    (r_l1_dn, p_l1_dn, r_opt_dn, p_opt_dn),
                    (r_l1_ep, p_l1_ep, r_opt_ep, p_opt_ep),
                )
            ):
                assert torch.equal(
                    pp._local_tensor, rp._local_tensor
                ), f"step {step_idx} param {idx} 0-ULP drift"
                assert torch.equal(
                    p_o.state[pp]["exp_avg"]._local_tensor,
                    r_o.state[rp]["exp_avg"]._local_tensor,
                )
                assert torch.equal(
                    p_o.state[pp]["exp_avg_sq"]._local_tensor,
                    r_o.state[rp]["exp_avg_sq"]._local_tensor,
                )
                assert torch.equal(p_o.state[pp]["step"], r_o.state[rp]["step"])
                assert float(p_o.state[pp]["step"].item()) == float(step_idx + 1)
                if "max_exp_avg_sq" in r_o.state[rp]:
                    assert torch.equal(
                        p_o.state[pp]["max_exp_avg_sq"]._local_tensor,
                        r_o.state[rp]["max_exp_avg_sq"]._local_tensor,
                    )

        assert exec_ref._completed_units == 4 * len(fwd_groups)
        assert torch.get_num_threads() == 1
    finally:
        if exec_ref is not None:
            exec_ref._on_unit_start_hook = None
            exec_ref.shutdown()
        offload_opt._get_fsdp_forward_tracker().reset()
        torch.set_num_threads(orig_threads)
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.trainer
@pytest.mark.contract
def test_forward_pipelined_cpu_adamw_forward_order_and_per_group_event_overlap() -> None:
    """Worker runs in observed Forward Execution Order and unshard waits strictly per group."""
    install_fsdp2_forward_pipeline_patch()
    offload_opt._get_fsdp_forward_tracker().reset()

    p0 = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    p1 = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    p2 = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    p3 = nn.Parameter(torch.ones((32,), dtype=torch.float32))

    # Deliberately register params in scrambled order [p3, p1, p0, p2].
    opt = torch.optim.AdamW([p3, p1, p0, p2], lr=1e-2, foreach=True)
    configure_cpu_offload_adamw(opt, forward_pipelined_step=True)
    ex = opt._cpu_offload_fwd_pipelined_executor
    ex._num_threads = 2

    g0 = _MockFsdpParamGroup("layer0", [p0])
    g1 = _MockFsdpParamGroup("layer1", [p1])
    g2 = _MockFsdpParamGroup("layer2", [p2])
    g3 = _MockFsdpParamGroup("layer3", [p3])
    gid_to_name = {id(g0): "layer0", id(g1): "layer1", id(g2): "layer2", id(g3): "layer3"}

    try:
        # Step 1 Forward discovers exact order: layer0 -> layer1 -> layer2 -> layer3.
        for g in (g0, g1, g2, g3):
            g.run_pre_forward()

        for p in (p0, p1, p2, p3):
            p.grad = torch.ones_like(p)

        exec_order: list[str] = []
        g1_entered = threading.Event()
        g1_release = threading.Event()
        g2_release = threading.Event()

        def _hook(gid: int) -> None:
            name = gid_to_name[gid]
            exec_order.append(name)
            if name == "layer1":
                g1_entered.set()
                assert g1_release.wait(timeout=5.0)
            elif name == "layer2":
                assert g2_release.wait(timeout=5.0)

        ex._on_unit_start_hook = _hook

        before0 = p0.detach().clone()
        before1 = p1.detach().clone()
        before2 = p2.detach().clone()
        opt.step()

        # Worker finishes layer0 and parks at layer1!
        assert g1_entered.wait(timeout=5.0)
        assert exec_order == ["layer0", "layer1"]

        # Step 2 layer0 pre_forward/unshard returns IMMEDIATELY even while layer1..3 are blocked!
        t0 = time.perf_counter()
        g0.run_pre_forward()
        assert (time.perf_counter() - t0) < 0.2
        assert not torch.equal(p0.detach(), before0)
        # layer1 has NOT completed yet!
        assert torch.equal(p1.detach(), before1)

        # Step 2 layer1 unshard blocks strictly until layer1 finishes (even while layer2 stays blocked!).
        l1_unsharded = threading.Event()

        def _wait_l1() -> None:
            g1.unshard()
            l1_unsharded.set()

        t_l1 = threading.Thread(target=_wait_l1)
        t_l1.start()
        time.sleep(0.03)
        assert not l1_unsharded.is_set(), "layer1 unshard must wait on layer1 AdamW event"
        g1_release.set()
        t_l1.join(timeout=5.0)
        assert l1_unsharded.is_set()
        assert not torch.equal(p1.detach(), before1)
        # layer2 is still blocked!
        assert torch.equal(p2.detach(), before2)

        # _to_sharded (triggered by module.state_dict() / get_per_tensor_param()) waits on layer2!
        l2_sharded = threading.Event()

        def _wait_l2_sd() -> None:
            g2.run_to_sharded()
            l2_sharded.set()

        t_l2 = threading.Thread(target=_wait_l2_sd)
        t_l2.start()
        time.sleep(0.03)
        assert not l2_sharded.is_set(), "_to_sharded must wait for pending layer2 AdamW"
        g2_release.set()
        t_l2.join(timeout=5.0)
        assert l2_sharded.is_set()
        assert not torch.equal(p2.detach(), before2)

        drain_forward_pipelined_cpu_adamw(opt)
        assert exec_order == ["layer0", "layer1", "layer2", "layer3"]
    finally:
        ex._on_unit_start_hook = None
        ex.shutdown()
        offload_opt._get_fsdp_forward_tracker().reset()


@pytest.mark.trainer
@pytest.mark.contract
def test_forward_pipelined_cpu_adamw_failsafe_drains_mixed_params_and_error_recovery(
    monkeypatch,
) -> None:
    """Verify state_dict/DCP drains, mixed sync+async params, hooks/closures, and error recovery."""
    from torch.distributed.checkpoint import state_dict as dcp_sd

    install_fsdp2_cpu_offload_opt()
    offload_opt._get_fsdp_forward_tracker().reset()

    # Cap scoped CPU threads so parallel pytest -n workers never spin up 100+ OpenMP
    # threads per worker and starve deterministic event handshakes under heavy CPU load.
    orig_threads = torch.get_num_threads()
    monkeypatch.setattr(offload_opt, "optimal_cpu_offload_threads", lambda local_world_size=None: 2)
    torch.set_num_threads(1)

    # 1. Mixed optimizer: p_fsdp (tracked FSDP2 offloaded) + p_plain (un-sharded non-FSDP2 CPU param).
    p_fsdp = nn.Parameter(torch.ones((16,), dtype=torch.float32))
    p_plain = nn.Parameter(torch.ones((16,), dtype=torch.float32))
    opt = torch.optim.AdamW([p_fsdp, p_plain], lr=1e-2, foreach=True)
    configure_cpu_offload_adamw(opt, forward_pipelined_step=True)
    ex = opt._cpu_offload_fwd_pipelined_executor
    ex._num_threads = 2
    g_fsdp = _MockFsdpParamGroup("fsdp_blk", [p_fsdp])
    extra_executors: list[_ForwardPipelinedCpuAdamWExecutor] = []
    active_releases: list[threading.Event] = []

    def _run_gated_drain(drain_fn, *, step_fn, verify_parked=None):
        """Deterministically prove ``drain_fn`` enters ``ex.drain()`` and waits until worker finishes."""
        worker_entered = threading.Event()
        release = threading.Event()
        drain_entered = threading.Event()
        drain_done = threading.Event()
        drain_result: list[object] = []
        drain_error: list[BaseException] = []
        active_releases.append(release)

        def _hook(_gid: int) -> None:
            worker_entered.set()
            assert release.wait(timeout=30.0), "Timed out waiting to release gated fwdpipe worker"

        orig_drain = ex.drain

        def _watched_drain() -> None:
            drain_entered.set()
            orig_drain()

        ex._on_unit_start_hook = _hook
        try:
            step_fn()
            assert worker_entered.wait(timeout=30.0), "Timed out waiting for fwdpipe worker entry"
            if verify_parked is not None:
                verify_parked()

            ex.drain = _watched_drain

            def _caller() -> None:
                try:
                    drain_result.append(drain_fn())
                except BaseException as exc:  # pragma: no cover - surfaced below
                    drain_error.append(exc)
                finally:
                    drain_done.set()

            caller = threading.Thread(target=_caller, daemon=True)
            caller.start()
            try:
                assert drain_entered.wait(timeout=30.0), "drain_fn did not invoke ex.drain()"
                assert not drain_done.is_set(), "drain_fn returned before gated worker finished"
            finally:
                release.set()
            caller.join(timeout=30.0)
            assert drain_done.is_set(), "Timed out waiting for drain_fn completion"
            assert not drain_error, f"drain_fn raised unexpectedly: {drain_error[0]!r}"
            return drain_result[0]
        finally:
            release.set()
            ex.drain = orig_drain
            ex._on_unit_start_hook = None

    try:
        g_fsdp.run_pre_forward()

        # opt.state_dict() MUST drain pending forward-pipelined work before reading state!
        before_plain = p_plain.detach().clone()
        before_fsdp = p_fsdp.detach().clone()

        def _step_mixed() -> None:
            p_fsdp.grad = torch.ones_like(p_fsdp)
            p_plain.grad = torch.ones_like(p_plain)
            opt.step()

        def _check_mixed_parked() -> None:
            # Non-FSDP2 param MUST already be updated synchronously before opt.step() returned!
            assert not torch.equal(p_plain.detach(), before_plain)
            # FSDP2 param is deterministically parked on worker hook!
            assert torch.equal(p_fsdp.detach(), before_fsdp)
            assert p_fsdp.grad is None

        sd = _run_gated_drain(
            opt.state_dict,
            step_fn=_step_mixed,
            verify_parked=_check_mixed_parked,
        )
        assert not torch.equal(p_fsdp.detach(), before_fsdp)
        assert len(sd["state"]) == 2

        # DCP _init_optim_state MUST also drain pending work before inspecting opt.state!
        before_fsdp2 = p_fsdp.detach().clone()

        def _step_fsdp_only() -> None:
            p_fsdp.grad = torch.ones_like(p_fsdp)
            opt.step()

        def _check_fsdp_eq(expected: torch.Tensor) -> None:
            assert torch.equal(p_fsdp.detach(), expected)

        _run_gated_drain(
            lambda: dcp_sd._init_optim_state(opt),
            step_fn=_step_fsdp_only,
            verify_parked=lambda: _check_fsdp_eq(before_fsdp2),
        )
        assert not torch.equal(p_fsdp.detach(), before_fsdp2)

        # release_async_cpu_grad_acc_buffers() drains pending forward-pipelined work & frees scratch.
        ex._clip_scratch[0] = torch.empty((1024,), dtype=torch.uint8)
        before_fsdp3 = p_fsdp.detach().clone()
        released = _run_gated_drain(
            release_async_cpu_grad_acc_buffers,
            step_fn=_step_fsdp_only,
            verify_parked=lambda: _check_fsdp_eq(before_fsdp3),
        )
        assert released is True
        assert not torch.equal(p_fsdp.detach(), before_fsdp3)
        assert ex._clip_scratch[0] is None

        # 2. Worker exception propagation: EVEN IF worker clears all events before pre_forward runs,
        #    next pre_forward MUST surface the error immediately (zero silent weight corruption)!
        def _boom(_gid: int) -> None:
            raise RuntimeError("simulated fwdpipe worker crash")

        ex._on_unit_start_hook = _boom
        p_fsdp.grad = torch.ones_like(p_fsdp)
        opt.step()
        # Wait until worker thread finishes processing & clearing events BEFORE calling pre_forward!
        ex._queue.join()
        with pytest.raises(RuntimeError, match="simulated fwdpipe worker crash"):
            g_fsdp.run_pre_forward()

        # Executor recovers cleanly on subsequent step!
        ex._on_unit_start_hook = None
        before_rec = p_fsdp.detach().clone()
        p_fsdp.grad = torch.ones_like(p_fsdp)
        opt.step()
        g_fsdp.run_pre_forward()
        assert not torch.equal(p_fsdp.detach(), before_rec)

        # 3. Closure, step_pre_hook, and reshard_after_backward=False fall back synchronously!
        p_cl = nn.Parameter(torch.ones((16,), dtype=torch.float32))
        opt_cl = torch.optim.AdamW([p_cl], lr=1e-2, foreach=True)
        configure_cpu_offload_adamw(opt_cl, forward_pipelined_step=True)
        extra_executors.append(opt_cl._cpu_offload_fwd_pipelined_executor)
        g_cl = _MockFsdpParamGroup("cl_blk", [p_cl])
        g_cl.run_pre_forward()
        before_cl = p_cl.detach().clone()

        def _closure() -> torch.Tensor:
            p_cl.grad = torch.ones_like(p_cl)
            return torch.tensor(2.5)

        val = opt_cl.step(_closure)
        assert float(val.item()) == 2.5
        assert not torch.equal(p_cl.detach(), before_cl)

        p_hk = nn.Parameter(torch.ones((16,), dtype=torch.float32))
        opt_hk = torch.optim.AdamW([p_hk], lr=1e-2, foreach=True)
        seen_hook: list[bool] = []
        opt_hk.register_step_pre_hook(lambda _o, _a, _kw: seen_hook.append(p_hk.grad is not None))
        configure_cpu_offload_adamw(opt_hk, forward_pipelined_step=True)
        extra_executors.append(opt_hk._cpu_offload_fwd_pipelined_executor)
        g_hk = _MockFsdpParamGroup("hk_blk", [p_hk])
        g_hk.run_pre_forward()
        before_hk = p_hk.detach().clone()
        p_hk.grad = torch.ones_like(p_hk)
        opt_hk.step()
        assert seen_hook == [True]
        assert not torch.equal(p_hk.detach(), before_hk)

        p_noreshard = nn.Parameter(torch.ones((16,), dtype=torch.float32))
        opt_nr = torch.optim.AdamW([p_noreshard], lr=1e-2, foreach=True)
        configure_cpu_offload_adamw(opt_nr, forward_pipelined_step=True)
        extra_executors.append(opt_nr._cpu_offload_fwd_pipelined_executor)
        g_nr = _MockFsdpParamGroup("nr_blk", [p_noreshard], reshard_after_backward=False)
        g_nr.run_pre_forward()
        before_nr = p_noreshard.detach().clone()
        p_noreshard.grad = torch.ones_like(p_noreshard)
        opt_nr.step()
        assert not torch.equal(p_noreshard.detach(), before_nr)
        assert opt_nr._cpu_offload_fwd_pipelined_executor._enqueued_units == 0
    finally:
        for rel in active_releases:
            rel.set()
        ex._on_unit_start_hook = None
        for extra_ex in extra_executors:
            extra_ex.shutdown()
        ex.shutdown()
        offload_opt._get_fsdp_forward_tracker().reset()
        torch.set_num_threads(orig_threads)


@pytest.mark.trainer
@pytest.mark.contract
def test_deferred_cpu_grad_clip_0ulp_zero_writeback_and_failsafe_materialization(
    monkeypatch,
) -> None:
    """Verify deferred_cpu_grad_clip skips mul_ writeback, matches 0-ULP, and materializes on early exit."""
    install_fsdp2_cpu_offload_opt()
    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
    monkeypatch.setattr(veomni_clip_mod, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(offload_opt, "_CLIP_CHUNK_BYTES", 256)
    fake_ps = SimpleNamespace(dp_mode="fsdp2", dp_replicate_enabled=False, fsdp_group=None)
    monkeypatch.setattr(veomni_clip_mod, "get_parallel_state", lambda: fake_ps)

    gen = torch.Generator().manual_seed(777)
    w1 = torch.randn((17, 19), generator=gen, dtype=torch.float32)
    w2 = torch.randn((13, 15), generator=gen, dtype=torch.float32)
    g1 = torch.randn((17, 19), generator=gen, dtype=torch.float32) * 5.0
    g2 = torch.randn((13, 15), generator=gen, dtype=torch.float32) * 5.0

    # 1. Synchronous (forward_pipelined_step=False) deferred clip: 0 mul_ calls, 0-ULP match, p.grad=None!
    r1, r2 = nn.Parameter(w1.clone()), nn.Parameter(w2.clone())
    r1.grad, r2.grad = g1.clone(), g2.clone()
    r_opt = torch.optim.AdamW([r1, r2], lr=1e-2, weight_decay=0.01, fused=True, foreach=False)

    class _TwoParamMod(nn.Module):
        def __init__(self, a: nn.Parameter, b: nn.Parameter) -> None:
            super().__init__()
            self._fsdp_cpu_offload_enabled = True
            self.a = a
            self.b = b

    veomni_clip_mod.clip_grad_norm(_TwoParamMod(r1, r2), max_norm=1.0, norm_type=2.0)
    r_opt.step()

    p1, p2 = nn.Parameter(w1.clone()), nn.Parameter(w2.clone())
    p_opt = torch.optim.AdamW([p1, p2], lr=1e-2, weight_decay=0.01, foreach=True)
    configure_cpu_offload_adamw(p_opt, forward_pipelined_step=False)

    _MulSpyTensor.mul_calls = 0
    p1.grad = g1.clone().as_subclass(_MulSpyTensor)
    p2.grad = g2.clone().as_subclass(_MulSpyTensor)
    with deferred_cpu_grad_clip(p_opt):
        veomni_clip_mod.clip_grad_norm(_TwoParamMod(p1, p2), max_norm=1.0, norm_type=2.0)
        assert _MulSpyTensor.mul_calls == 0, "Deferred clip MUST skip synchronous g.mul_!"
        p_opt.step()
    assert _MulSpyTensor.mul_calls == 0, "Chunked out=scratch MUST skip in-place g.mul_!"
    assert p1.grad is None and p2.grad is None, "Never leave stale unscaled p.grad behind!"
    assert torch.equal(p1.detach(), r1.detach())
    assert torch.equal(p2.detach(), r2.detach())
    assert torch.equal(p_opt.state[p1]["exp_avg"], r_opt.state[r1]["exp_avg"])
    assert torch.equal(p_opt.state[p1]["exp_avg_sq"], r_opt.state[r1]["exp_avg_sq"])
    assert torch.equal(p_opt.state[p2]["exp_avg"], r_opt.state[r2]["exp_avg"])
    assert torch.equal(p_opt.state[p2]["exp_avg_sq"], r_opt.state[r2]["exp_avg_sq"])

    # 2. Early exit WITHOUT opt.step(): __exit__ MUST materialize exact clipped p.grad!
    _MulSpyTensor.mul_calls = 0
    p1.grad = g1.clone().as_subclass(_MulSpyTensor)
    p2.grad = g2.clone().as_subclass(_MulSpyTensor)
    with deferred_cpu_grad_clip(p_opt):
        norm_exit = veomni_clip_mod.clip_grad_norm(_TwoParamMod(p1, p2), max_norm=1.0, norm_type=2.0)
        assert _MulSpyTensor.mul_calls == 0
    assert _MulSpyTensor.mul_calls == 2, "Context exit without opt.step() MUST materialize g.mul_!"
    expected_coef = torch.tensor(1.0 / (float(norm_exit.item()) + 1e-6), dtype=torch.float32)
    assert torch.equal(p1.grad, g1 * expected_coef)
    assert torch.equal(p2.grad, g2 * expected_coef)

    # 3. Non-finite skip (clip -> opt.zero_grad() inside deferred scope): zero wasted mul_ calls!
    _MulSpyTensor.mul_calls = 0
    p1.grad = g1.clone().as_subclass(_MulSpyTensor)
    p2.grad = g2.clone().as_subclass(_MulSpyTensor)
    with deferred_cpu_grad_clip(p_opt):
        veomni_clip_mod.clip_grad_norm(_TwoParamMod(p1, p2), max_norm=1.0, norm_type=2.0)
        p_opt.zero_grad(set_to_none=True)
    assert _MulSpyTensor.mul_calls == 0
    assert p1.grad is None and p2.grad is None

    # 4. Double clip_grad_norm_ inside deferred scope: second norm materializes first clip first!
    p1.grad = g1.clone()
    p2.grad = g2.clone()
    with deferred_cpu_grad_clip(p_opt):
        n_first = veomni_clip_mod.clip_grad_norm(_TwoParamMod(p1, p2), max_norm=1.0, norm_type=2.0)
        assert float(n_first.item()) > 10.0
        n_second = veomni_clip_mod.clip_grad_norm(_TwoParamMod(p1, p2), max_norm=1.0, norm_type=2.0)
        assert abs(float(n_second.item()) - 1.0) < 1e-4

    p_opt._cpu_offload_fwd_pipelined_executor.shutdown()


# ---------------------------------------------------------------------------
# Component D — Bit-Exact 0-ULP AVX-512 CPU 128x128 UE8M0 FP8 Weight Quant
#               & Fused AVX-512 CPU AdamW + FP8 Quant Writeback
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_avx512_cpu_fp8_quant_weight_128x128_0ulp_and_edge_cases() -> None:
    """Verify bit-exact (diff_bits == 0) AVX-512 CPU 128x128 UE8M0 FP8 quant on edge cases & realistic shapes."""
    import ctypes
    from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128

    lib = offload_opt._get_avx512_cpu_offload_lib()
    if lib is None:
        pytest.skip("AVX-512 CPU offload library unavailable on this CPU")

    has_cuda = torch.cuda.is_available()

    def _ref_quant(w: torch.Tensor, *, dg: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if has_cuda:
            q_ref, s_ref = fp8_quantize_weight_128x128(
                w.cuda(), use_ue8m0=True, round_bf16=True, transform_for_deepgemm=dg
            )
            q_u8 = q_ref.view(torch.uint8).cpu()
            if s_ref.dtype is torch.int32:
                tw_ref = s_ref[..., ::128, :].contiguous().cpu()
            else:
                exp = (s_ref.view(torch.int32) >> 23) & 0xFF
                kt = exp.shape[-1]
                kp = (kt + 3) // 4
                if kp * 4 > kt:
                    exp = torch.nn.functional.pad(exp, (0, kp * 4 - kt))
                e4 = exp.view(*exp.shape[:-1], kp, 4)
                tw_ref = (
                    e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
                ).to(torch.int32).cpu()
            return q_u8, tw_ref
        # Pure CPU PyTorch oracle when running in CPU-only contract suite.
        q_ref, s_ref = fp8_quantize_weight_128x128(
            w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False
        )
        exp = (s_ref.view(torch.int32) >> 23) & 0xFF
        kt = exp.shape[-1]
        kp = (kt + 3) // 4
        if kp * 4 > kt:
            exp = torch.nn.functional.pad(exp, (0, kp * 4 - kt))
        e4 = exp.view(*exp.shape[:-1], kp, 4)
        tw_ref = (
            e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
        ).to(torch.int32)
        return q_ref.view(torch.uint8), tw_ref

    # Exhaustive edge cases: all 65,536 BF16 patterns, RNE ties, subnormals, +-0, +-448, inf/nan, tails.
    all_bf16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    w_all_f32 = all_bf16.float().reshape(256, 256).contiguous()
    w_fin_f32 = torch.where(torch.isfinite(w_all_f32), w_all_f32, torch.zeros_like(w_all_f32))

    f32_edge_bits = [
        0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x00800000,
        0x3F808000, 0x3F818000, 0x3F808001, 0x3F807FFF,
        0xBF808000, 0xBF818000, 0x7F7F7FFF, 0x7F7F8000,
        0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001,
        0x3FE00000, 0x3FE00001, 0x3FDFFFFF,
        0x38D1B717, 0x38D10000, 0x38D20000,
    ]
    edge_t = torch.tensor(
        [ctypes.c_int32(x).value for x in f32_edge_bits], dtype=torch.int32
    ).view(torch.float32)
    edge_blk = edge_t.repeat((128 * 128 // len(f32_edge_bits)) + 1)[: 128 * 128].reshape(128, 128)
    edge_fin = torch.where(
        torch.isfinite(edge_blk) & (edge_blk.abs() < 1e30), edge_blk, torch.zeros_like(edge_blk)
    )

    gen = torch.Generator().manual_seed(20261206)
    cases: list[tuple[str, torch.Tensor, bool]] = [
        ("randn_3d_512x1024", torch.randn((2, 512, 1024), generator=gen, dtype=torch.float32), True),
        ("bf16_in_3d", torch.randn((2, 256, 512), generator=gen, dtype=torch.bfloat16), True),
        ("subnormal_small", torch.randn((256, 256), generator=gen, dtype=torch.float32) * 1e-6, True),
        (
            "zeros_negzeros",
            torch.tensor([0.0, -0.0] * (128 * 64), dtype=torch.float32).reshape(128, 128),
            True,
        ),
        (
            "ties_and_448",
            torch.tensor(
                [
                    0.0, -0.0, 448.0, -448.0, 432.0, -432.0, 1.0, 1.0625,
                    1.1875, 1.3125, 2.0**-10, 3 * 2.0**-10, 15 * 2.0**-10,
                    1e-4, 1.75 * 256.0, 1.75 * 256.0 + 1.0,
                ]
                * 1024,
                dtype=torch.float32,
            ).reshape(128, 128),
            True,
        ),
        ("all_finite_bf16", w_fin_f32, True),
        ("edge_f32_ties_finite", edge_fin, True),
        ("non128_tail_N_193x256", torch.randn((193, 256), generator=gen, dtype=torch.float32), True),
        ("non128_tail_NK_193x300", torch.randn((193, 300), generator=gen, dtype=torch.float32), False),
        ("non512_K_256x384", torch.randn((256, 384), generator=gen, dtype=torch.float32), True),
        ("tiny_13x17", torch.randn((13, 17), generator=gen, dtype=torch.float32), False),
        ("glm5_gate_up_slice", torch.randn((2, 1024, 6144), generator=gen, dtype=torch.float32), True),
        ("glm5_down_slice", torch.randn((2, 1536, 2048), generator=gen, dtype=torch.float32), True),
    ]
    if has_cuda:
        # Inf/NaN hardware PTX parity (PyTorch CPU .clamp(-448,448) differs on NaN/Inf vs SM100 satfinite).
        cases.extend(
            [
                ("all_65536_bf16", w_all_f32, True),
                ("edge_f32_with_inf_nan", edge_blk, True),
                (
                    "inf_block",
                    torch.cat(
                        [torch.full((128, 64), float("inf")), torch.full((128, 64), float("-inf"))],
                        dim=1,
                    ),
                    True,
                ),
                (
                    "nan_block",
                    torch.cat(
                        [torch.full((128, 64), float("nan")), torch.full((128, 64), -float("nan"))],
                        dim=1,
                    ),
                    True,
                ),
            ]
        )

    for name, w, dg in cases:
        w = w.contiguous()
        q_ref, tw_ref = _ref_quant(w, dg=dg)
        got = offload_opt.quantize_fp8_weight_128x128_cpu(w, num_threads=4)
        assert got is not None
        q_cpu, tw_cpu = got
        assert torch.equal(q_cpu, q_ref), (
            f"AVX-512 FP8 q_u8 mismatch on {name}: diff_bits={(q_cpu != q_ref).sum().item()}"
        )
        assert torch.equal(tw_cpu, tw_ref), (
            f"AVX-512 FP8 tile_words mismatch on {name}: diff={(tw_cpu != tw_ref).sum().item()}"
        )


@pytest.mark.trainer
@pytest.mark.contract
def test_fused_avx512_cpu_adamw_fp8_quant_0ulp_and_throughput() -> None:
    """Verify bit-exact (0-ULP) fused AVX-512 AdamW+FP8 quant vs unfused AdamW + FP8 quant."""
    from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128

    lib = offload_opt._get_avx512_cpu_offload_lib()
    if lib is None:
        pytest.skip("AVX-512 CPU offload library unavailable on this CPU")

    gen = torch.Generator().manual_seed(4242)
    B, N, K = 2, 256, 640  # non-512 K (5 k_tiles -> 2 k_packed words with trailing zero bytes!)
    n_tiles, k_tiles = N // 128, K // 128
    k_packed = (k_tiles + 3) // 4

    w0 = torch.randn((B, N, K), generator=gen, dtype=torch.float32) * 0.25
    g_bf16 = torch.randn((B, N, K), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    g_f32 = torch.randn((B, N, K), generator=gen, dtype=torch.float32)
    m_bf0 = torch.randn((B, N, K), generator=gen, dtype=torch.float32).to(torch.bfloat16) * 0.01
    v_bf0 = torch.rand((B, N, K), generator=gen, dtype=torch.float32).to(torch.bfloat16) * 0.01
    m_f32_0 = m_bf0.float().clone()
    v_f32_0 = v_bf0.float().clone()

    lr, b1, b2, wd, eps = 1e-3, 0.9, 0.95, 0.01, 1e-8
    step_num = 3
    bc1_inv = 1.0 / (1.0 - b1**step_num)
    bc2_inv_sqrt = (1.0 / (1.0 - b2**step_num)) ** 0.5
    seed = ((step_num * 0x9E3779B9) ^ 0x85EBCA6B) & 0xFFFFFFFF

    # 1. Fused BF16 m/v SR + FP8 quant vs unfused adamw_f32p_bf16mv_sr + FP8 quant (BF16 & FP32 grad, clipped & unclipped).
    for g_t, g_is_bf16, gs, maximize in (
        (g_bf16, 1, 1.0, 0),
        (g_bf16, 1, 0.37, 1),
        (g_f32, 0, 0.61, 0),
    ):
        p_ref, m_ref, v_ref = w0.clone(), m_bf0.clone(), v_bf0.clone()
        lib.adamw_f32p_bf16mv_sr(
            p_ref.data_ptr(), g_t.data_ptr(), m_ref.data_ptr(), v_ref.data_ptr(),
            p_ref.numel(), g_is_bf16, lr, b1, b2, wd, eps, bc1_inv, bc2_inv_sqrt, gs, maximize, seed, 4,
        )
        q_ref_t, tw_ref_t = offload_opt.quantize_fp8_weight_128x128_cpu(p_ref, num_threads=4)  # type: ignore[misc]

        p_fus, m_fus, v_fus = w0.clone(), m_bf0.clone(), v_bf0.clone()
        q_fus = torch.empty((B, N, K), dtype=torch.uint8)
        tw_fus = torch.empty((B, n_tiles, k_packed), dtype=torch.int32)
        lib.adamw_f32p_bf16mv_sr_fp8_quant(
            p_fus.data_ptr(), g_t.data_ptr(), m_fus.data_ptr(), v_fus.data_ptr(),
            q_fus.data_ptr(), tw_fus.data_ptr(), B, N, K, g_is_bf16,
            lr, b1, b2, wd, eps, bc1_inv, bc2_inv_sqrt, gs, maximize, seed, 4,
        )
        assert torch.equal(p_fus, p_ref), "Fused BF16-mv p must be 0-ULP identical to unfused"
        assert torch.equal(m_fus, m_ref), "Fused BF16-mv m must be 0-ULP identical to unfused"
        assert torch.equal(v_fus, v_ref), "Fused BF16-mv v must be 0-ULP identical to unfused"
        assert torch.equal(q_fus, q_ref_t), "Fused BF16-mv q_u8 must be 0-ULP identical"
        assert torch.equal(tw_fus, tw_ref_t), "Fused BF16-mv tile_words must be 0-ULP identical"
        if torch.cuda.is_available():
            q_gpu, s_gpu = fp8_quantize_weight_128x128(
                p_ref.cuda(), use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
            )
            assert torch.equal(q_fus, q_gpu.view(torch.uint8).cpu())
            assert torch.equal(tw_fus, s_gpu[..., ::128, :].contiguous().cpu())

    # 2. Fused FP32 m/v + FP8 quant vs unfused adamw_f32p_bf16g_f32mv + FP8 quant.
    p_ref2, m_ref2, v_ref2 = w0.clone(), m_f32_0.clone(), v_f32_0.clone()
    lib.adamw_f32p_bf16g_f32mv(
        p_ref2.data_ptr(), g_bf16.data_ptr(), m_ref2.data_ptr(), v_ref2.data_ptr(),
        p_ref2.numel(), lr, b1, b2, wd, eps, bc1_inv, bc2_inv_sqrt, 0.5, 0, 4,
    )
    q_ref2, tw_ref2 = offload_opt.quantize_fp8_weight_128x128_cpu(p_ref2, num_threads=4)  # type: ignore[misc]
    p_fus2, m_fus2, v_fus2 = w0.clone(), m_f32_0.clone(), v_f32_0.clone()
    q_fus2 = torch.empty((B, N, K), dtype=torch.uint8)
    tw_fus2 = torch.empty((B, n_tiles, k_packed), dtype=torch.int32)
    lib.adamw_f32p_f32mv_fp8_quant(
        p_fus2.data_ptr(), g_bf16.data_ptr(), m_fus2.data_ptr(), v_fus2.data_ptr(),
        q_fus2.data_ptr(), tw_fus2.data_ptr(), B, N, K, 1,
        lr, b1, b2, wd, eps, bc1_inv, bc2_inv_sqrt, 0.5, 0, 4,
    )
    assert torch.equal(p_fus2, p_ref2)
    assert torch.equal(m_fus2, m_ref2)
    assert torch.equal(v_fus2, v_ref2)
    assert torch.equal(q_fus2, q_ref2)
    assert torch.equal(tw_fus2, tw_ref2)


@pytest.mark.trainer
@pytest.mark.contract
def test_forward_order_tracker_ignores_backward_checkpoint_recompute() -> None:
    """Verify patched FSDPParamGroup.pre_forward does not overwrite forward order during backward AC recompute."""
    from torch.distributed.fsdp._fully_shard import _fsdp_common as fsdp_common
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fsdp_param_group

    install_fsdp2_cpu_offload_opt()
    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()

    p0 = nn.Parameter(torch.zeros((8,), dtype=torch.float32))
    p1 = nn.Parameter(torch.zeros((8,), dtype=torch.float32))
    p2 = nn.Parameter(torch.zeros((8,), dtype=torch.float32))
    g0 = _MockFsdpParamGroup("layer0", [p0])
    g1 = _MockFsdpParamGroup("layer1", [p1])
    g2 = _MockFsdpParamGroup("layer2", [p2])

    try:
        # Simulate forward pass: layer0 -> layer1 -> layer2.
        g0.run_pre_forward()
        g1.run_pre_forward()
        g2.run_pre_forward()
        assert [
            tracker.get_group_order_rank(g0),
            tracker.get_group_order_rank(g1),
            tracker.get_group_order_rank(g2),
        ] == [0, 1, 2]

        # Invoke patched FSDPParamGroup.pre_forward in REVERSE order during real autograd backward!
        x = torch.randn((4, 4), requires_grad=True)
        seen_in_bw: list[bool] = []

        class _RecomputeHook(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp * 2.0

            @staticmethod
            def backward(ctx, grad_out):
                seen_in_bw.append(bool(fsdp_common.is_bw()))
                for g in (g2, g1, g0):
                    try:
                        fsdp_param_group.FSDPParamGroup.pre_forward(g, None, (), {})
                    except AttributeError:
                        # orig_pre_forward accesses real FSDPParamGroup fields after our guard.
                        pass
                return grad_out * 2.0

        _RecomputeHook.apply(x).sum().backward()
        assert seen_in_bw == [True]
        assert [
            tracker.get_group_order_rank(g0),
            tracker.get_group_order_rank(g1),
            tracker.get_group_order_rank(g2),
        ] == [0, 1, 2]
    finally:
        tracker.reset()


@pytest.mark.trainer
@pytest.mark.contract
def test_summarize_cpu_offload_adamw_state_config_and_mixed_device_group() -> None:
    """Verify BF16/FP32 moment summary (pre- & post-step, MultiOptimizer) and mixed-device group safety."""
    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
        _resolve_cpu_adamw_state_dtype,
        enable_precision_aware_cpu_adamw_states,
        summarize_cpu_offload_adamw_state_config,
    )

    p_big_ep = nn.Parameter(torch.randn((16, 16), dtype=torch.float32))
    p_big_dense = nn.Parameter(torch.randn((16, 8), dtype=torch.float32))
    p_small_router = nn.Parameter(torch.randn((8,), dtype=torch.float32))
    p_meta = nn.Parameter(torch.empty((4,), dtype=torch.float32, device="meta"))

    opt_ep = torch.optim.AdamW([p_big_ep], lr=1e-3, foreach=True)
    opt_dense = torch.optim.AdamW([p_big_dense, p_small_router, p_meta], lr=1e-3, foreach=True)
    multi = SimpleNamespace(optimizers_dict={"ep": opt_ep, "non_extra_parallel": opt_dense})

    # 1. Default FP32 state config before enabling precision-aware BF16 states.
    configure_cpu_offload_adamw(multi)
    s_fp32 = summarize_cpu_offload_adamw_state_config(multi)
    assert s_fp32["state_dtype"] == "float32"
    assert s_fp32["leaf_optimizers"] == 2
    assert s_fp32["bf16_state_params"] == 0
    assert s_fp32["fp32_state_params"] == 3
    assert s_fp32["bf16_state_elems_pct"] == 0.0

    # 2. Mixed CPU + non-CPU param group (p_meta) MUST still receive BF16 config for CPU params,
    #    while _resolve_cpu_adamw_state_dtype guards non-CPU params and FP32-excluded router params.
    updated = enable_precision_aware_cpu_adamw_states(
        multi,
        state_dtype=torch.bfloat16,
        exclude_param_ids={id(p_small_router)},
    )
    assert updated == 2
    assert _resolve_cpu_adamw_state_dtype(opt_dense.param_groups[0], p_big_dense) is torch.bfloat16
    assert _resolve_cpu_adamw_state_dtype(opt_dense.param_groups[0], p_small_router) is None
    assert _resolve_cpu_adamw_state_dtype(opt_dense.param_groups[0], p_meta) is None

    s_mixed = summarize_cpu_offload_adamw_state_config(multi)
    assert s_mixed["state_dtype"] == "bfloat16_mixed_fp32_small"
    assert s_mixed["bf16_state_params"] == 2
    assert s_mixed["fp32_state_params"] == 1
    assert s_mixed["bf16_state_elems"] == 256 + 128
    assert s_mixed["fp32_state_elems"] == 8
    assert s_mixed["bf16_state_elems_pct"] > 97.0

    # 3. Pure BF16 config + realized post-step state verification on real AdamW step.
    p_only_cpu = nn.Parameter(torch.randn((8, 8), dtype=torch.float32))
    opt_pure = torch.optim.AdamW([p_only_cpu], lr=1e-3, foreach=True)
    configure_cpu_offload_adamw(opt_pure, state_dtype=torch.bfloat16)
    s_pre = summarize_cpu_offload_adamw_state_config(opt_pure)
    assert s_pre["state_dtype"] == "bfloat16"
    assert s_pre["bf16_state_params"] == 1
    assert s_pre["fp32_state_params"] == 0
    assert s_pre["bf16_state_elems_pct"] == 100.0

    p_only_cpu.grad = torch.randn_like(p_only_cpu)
    opt_pure.step()
    assert opt_pure.state[p_only_cpu]["exp_avg"].dtype is torch.bfloat16
    assert opt_pure.state[p_only_cpu]["exp_avg_sq"].dtype is torch.bfloat16
    s_post = summarize_cpu_offload_adamw_state_config(opt_pure)
    assert s_post["state_dtype"] == "bfloat16"
    assert s_post["bf16_state_params"] == 1
    assert s_post["fp32_state_params"] == 0

    # 4. Forward-pipelined 2-step regression: a mixed leaf containing BOTH a tracked
    #    reshard_after_backward=True BF16-moment param AND an untracked/root FP32-moment param
    #    MUST NEVER promote the tracked param's BF16 exp_avg/exp_avg_sq back to FP32 on Step 2!
    install_fsdp2_cpu_offload_opt()
    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()
    try:
        p_layer_dense = nn.Parameter(torch.randn((16, 16), dtype=torch.float32))
        p_root_embed = nn.Parameter(torch.randn((16, 8), dtype=torch.float32))
        g_layer = _MockFsdpParamGroup("layer0", [p_layer_dense], reshard_after_backward=True)
        g_root = _MockFsdpParamGroup("root", [p_root_embed], reshard_after_backward=False)

        opt_pipe = torch.optim.AdamW([p_layer_dense, p_root_embed], lr=1e-3, foreach=True)
        configure_cpu_offload_adamw(
            opt_pipe,
            forward_pipelined_step=True,
            state_dtype=torch.bfloat16,
            fp32_state_param_ids={id(p_root_embed)},
        )
        for _step_idx in range(2):
            g_root.run_pre_forward()
            g_layer.run_pre_forward()
            p_layer_dense.grad = torch.randn_like(p_layer_dense)
            p_root_embed.grad = torch.randn_like(p_root_embed)
            opt_pipe.step()
            drain_forward_pipelined_cpu_adamw(opt_pipe)
            assert opt_pipe.state[p_layer_dense]["exp_avg"].dtype is torch.bfloat16
            assert opt_pipe.state[p_layer_dense]["exp_avg_sq"].dtype is torch.bfloat16
            assert opt_pipe.state[p_root_embed]["exp_avg"].dtype is torch.float32
            assert opt_pipe.state[p_root_embed]["exp_avg_sq"].dtype is torch.float32
        s_pipe = summarize_cpu_offload_adamw_state_config(opt_pipe)
        assert s_pipe["state_dtype"] == "bfloat16_mixed_fp32_small"
        assert s_pipe["bf16_state_params"] == 1
        assert s_pipe["fp32_state_params"] == 1
    finally:
        tracker.reset()


# ---------------------------------------------------------------------------
# Component B.3 — Opt-In Backward-Overlapped Per-Layer CPU AdamW (grad_accum==1)
# ---------------------------------------------------------------------------


def _make_mock_bf16_fsdp_param(sharded_param: torch.Tensor) -> SimpleNamespace:
    """Create a CPU-only mock FSDPParam compatible with _post_reduce_bf16_d2h_offload."""
    from torch.distributed.tensor import DTensor

    local_t = sharded_param._local_tensor if isinstance(sharded_param, DTensor) else sharded_param

    def _to_sharded_dtensor(local: torch.Tensor) -> torch.Tensor:
        if isinstance(sharded_param, DTensor):
            return DTensor(local, sharded_param._spec, requires_grad=False)
        return local

    return SimpleNamespace(
        offload_to_cpu=True,
        pin_memory=False,
        sharded_param=sharded_param,
        unsharded_param=sharded_param,
        _restore_spmd_types=lambda *_a, **_kw: None,
        sharded_size=tuple(local_t.shape),
        contiguous_sharded_stride=tuple(local_t.stride()),
        _sharding_spec=getattr(sharded_param, "_spec", None),
        grad_offload_event=None,
        to_sharded_dtensor=_to_sharded_dtensor,
    )


def _attach_post_backward_mock(
    group: _MockFsdpParamGroup,
    *,
    post_bwd_fn,
    modules: list[object] | None = None,
    post_forward_indices: list[int] | None = None,
    reduce_grads: bool = True,
    all_reduce_grads: bool = True,
) -> None:
    """Populate FSDPParamGroup fields needed by patched FSDPParamGroup.post_backward."""
    group.reduce_grads = reduce_grads
    group.all_reduce_grads = all_reduce_grads
    group.modules = [object()] if modules is None else modules
    group._post_forward_indices = [0] if post_forward_indices is None else post_forward_indices
    group._mock_post_bwd_fn = post_bwd_fn


@pytest.mark.trainer
@pytest.mark.contract
def test_backward_overlapped_cpu_adamw_5step_exact_0ulp_parity_and_slot_reuse(
    monkeypatch,
) -> None:
    """5-step exact diff_bits==0 parity vs standard ForwardPipelinedCpuAdamW + THP slot reuse."""
    import warnings
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg
    from torch.optim.lr_scheduler import LambdaLR

    from _shared.numerics import diff_bits
    from invariant_kernel.integrations.veomni import fp8_all_gather as fp8_ag

    install_fsdp2_cpu_offload_opt()
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    orig_threads = torch.get_num_threads()
    ref_exec = None
    bwd_exec = None
    cpu_offloader = fp8_ag._AsyncBf16GradOffloader(
        pool_size=4, queue_maxsize=3, pin_memory=False, num_threads=2
    )
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        torch.set_num_threads(1)
        offload_opt._get_fsdp_forward_tracker().reset()
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H", cpu_offloader)
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H_PID", os.getpid())

        # Monkeypatch FSDPParamGroup.post_backward's underlying orig_post_backward for mock groups
        # by routing non-real FSDPParamGroup instances to their `_mock_post_bwd_fn`.
        patched_pb = fpg.FSDPParamGroup.post_backward
        assert getattr(patched_pb, "_fsdp2_fwdpipe_patched", False)
        orig_pb_real = patched_pb._original_post_backward

        def _dispatch_orig_pb(self_grp, *args, **kwargs):
            fn = getattr(self_grp, "_mock_post_bwd_fn", None)
            if callable(fn):
                return fn()
            return orig_pb_real(self_grp, *args, **kwargs)

        # Install a patched post_backward wrapping _dispatch_orig_pb cleanly via reinstall.
        monkeypatch.setattr(fpg.FSDPParamGroup, "post_backward", _dispatch_orig_pb)
        install_fsdp2_forward_pipeline_patch()

        mesh = init_device_mesh("cpu", (1,))
        gen = torch.Generator().manual_seed(20261206)

        def _dt(t: torch.Tensor) -> DTensor:
            return DTensor.from_local(t, mesh, [Shard(0)])

        # Diverse shapes: 3D 128x128-aligned expert (with CPU FP8 L1 hook + BF16 m/v),
        # 2D dense BF16-grad + BF16 m/v, 2D router FP32-grad + FP32 m/v,
        # 1D norm FP32-grad + FP32 m/v, non-contiguous + prime tail amsgrad/maximize!
        w_l0_exp = torch.randn((2, 128, 256), generator=gen, dtype=torch.float32) * 0.2
        w_l0_dn = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.2
        w_l0_gate = torch.randn((8, 17), generator=gen, dtype=torch.float32) * 0.1
        w_l1_exp = torch.randn((2, 128, 256), generator=gen, dtype=torch.float32) * 0.2
        w_l1_norm = torch.randn((19,), generator=gen, dtype=torch.float32) * 0.1
        w_l1_nc = torch.randn((16, 16), generator=gen, dtype=torch.float32).t()

        def _build_pair():
            p_l0_exp = nn.Parameter(_dt(w_l0_exp.clone()))
            p_l0_dn = nn.Parameter(_dt(w_l0_dn.clone()))
            p_l0_gate = nn.Parameter(_dt(w_l0_gate.clone()))
            p_l1_exp = nn.Parameter(_dt(w_l1_exp.clone()))
            p_l1_norm = nn.Parameter(_dt(w_l1_norm.clone()))
            p_l1_nc = nn.Parameter(_dt(w_l1_nc.clone()))

            # Attach CPU FP8 L1 + GPU L2 hooks onto both expert weights.
            hooks = []
            for name, p in (("l0.exp", p_l0_exp), ("l1.exp", p_l1_exp)):
                hk = fp8_ag._Glm5Fp8AllGatherHook(
                    param_name=name,
                    orig_shape=tuple(p._local_tensor.shape),
                    shard_dim=1,
                    gpu_fp8_cache=False,
                    offload_to_cpu=True,
                    device=torch.device("cpu"),
                    cpu_fp8_cache=True,
                    gpu_l2_cache=True,
                )
                hk.fill_cpu_cache_from_local_cpu(p._local_tensor, num_threads=2)
                setattr(p, "_glm5_fp8_ag_hook", hk)
                hooks.append(hk)

            opt_ep = torch.optim.AdamW(
                [p_l1_exp, p_l0_exp], lr=5e-3, betas=(0.9, 0.95), weight_decay=0.01, foreach=True
            )
            opt_dn = torch.optim.AdamW(
                [p_l1_norm, p_l0_dn, p_l0_gate],
                lr=3e-3,
                betas=(0.9, 0.95),
                weight_decay=0.02,
                foreach=True,
            )
            opt_nc = torch.optim.AdamW(
                [p_l1_nc],
                lr=4e-3,
                betas=(0.85, 0.99),
                weight_decay=0.01,
                amsgrad=True,
                maximize=True,
                foreach=True,
            )
            multi = SimpleNamespace(
                optimizers_dict={"ep": opt_ep, "dn": opt_dn, "nc": opt_nc},
                step=lambda: [o.step() for o in (opt_ep, opt_dn, opt_nc)],
                zero_grad=lambda set_to_none=True: [
                    o.zero_grad(set_to_none=set_to_none) for o in (opt_ep, opt_dn, opt_nc)
                ],
            )
            configure_cpu_offload_adamw(
                multi,
                forward_pipelined_step=True,
                state_dtype=torch.bfloat16,
                fp32_state_param_ids={id(p_l0_gate), id(p_l1_norm), id(p_l1_nc)},
            )
            ex = multi._cpu_offload_fwd_pipelined_executor
            ex._num_threads = 2

            model = nn.Module()
            model._glm5_fp8_ag_hooks = hooks
            fp8_ag.hook_optimizer_fp8_cache_invalidation(
                multi, model, bf16_optimizer_states=False
            )

            scheds = [
                LambdaLR(opt_ep, lr_lambda=lambda s: 1.0 / (1.0 + 0.1 * s)),
                LambdaLR(opt_dn, lr_lambda=lambda s: 0.9 ** s),
                LambdaLR(opt_nc, lr_lambda=lambda s: 1.0 / (s + 1)),
            ]

            g_l0_dn = _MockFsdpParamGroup("l0_dn", [p_l0_dn, p_l0_gate])
            g_l0_exp = _MockFsdpParamGroup("l0_exp", [p_l0_exp])
            g_l1_dn = _MockFsdpParamGroup("l1_dn", [p_l1_norm, p_l1_nc])
            g_l1_exp = _MockFsdpParamGroup("l1_exp", [p_l1_exp])
            groups = [g_l0_dn, g_l0_exp, g_l1_dn, g_l1_exp]
            for g in groups:
                g.fsdp_params = [_make_mock_bf16_fsdp_param(fp.sharded_param) for fp in g.fsdp_params]

            return (
                [p_l0_exp, p_l0_dn, p_l0_gate, p_l1_exp, p_l1_norm, p_l1_nc],
                [opt_ep, opt_dn, opt_nc],
                multi,
                ex,
                hooks,
                scheds,
                groups,
            )

        ref_ps, ref_opts, ref_multi, ref_exec, ref_hooks, ref_scheds, ref_groups = _build_pair()
        bwd_ps, bwd_opts, bwd_multi, bwd_exec, bwd_hooks, bwd_scheds, bwd_groups = _build_pair()

        # Pre-generate 5 steps of identical gradients.
        step_grads = []
        for s in range(5):
            step_grads.append(
                [
                    torch.randn(w_l0_exp.shape, generator=gen, dtype=torch.bfloat16) * (0.2 + 0.05 * s),
                    torch.randn(w_l0_dn.shape, generator=gen, dtype=torch.bfloat16) * (0.2 + 0.05 * s),
                    torch.randn(w_l0_gate.shape, generator=gen, dtype=torch.float32) * (0.1 + 0.02 * s),
                    torch.randn(w_l1_exp.shape, generator=gen, dtype=torch.bfloat16) * (0.2 + 0.05 * s),
                    torch.randn(w_l1_norm.shape, generator=gen, dtype=torch.float32) * (0.1 + 0.02 * s),
                    torch.randn(w_l1_nc.shape, generator=gen, dtype=torch.float32) * (0.1 + 0.02 * s),
                ]
            )

        bwd_bf16_grad_ptrs_step0: list[int] = []
        bwd_bf16_grad_reuse_hits = 0

        for step_idx in range(5):
            gs = step_grads[step_idx]
            g_l0_exp_t, g_l0_dn_t, g_l0_gate_t, g_l1_exp_t, g_l1_norm_t, g_l1_nc_t = gs

            # Forward pass on both models (discovers order & waits on prior step's per-group events).
            for g in ref_groups:
                g.run_pre_forward()
            for g in bwd_groups:
                g.run_pre_forward()
            for hk in bwd_hooks:
                # Simulate Forward populating GPU L2 from CPU L1.
                assert hk._cache_valid is True
                hk._gpu_l2_valid = True

            # --- Reference: standard forward-pipelined CPU AdamW (no backward overlap) ---
            r_stream = _FakeStream()
            for grp, bf16_g_list, f32_pairs in (
                (ref_groups[3], [(0, g_l1_exp_t)], []),
                (ref_groups[2], [], [(0, g_l1_norm_t), (1, g_l1_nc_t)]),
                (ref_groups[1], [(0, g_l0_exp_t)], []),
                (ref_groups[0], [(0, g_l0_dn_t)], [(1, g_l0_gate_t)]),
            ):
                if bf16_g_list:
                    fps = [grp.fsdp_params[idx] for idx, _ in bf16_g_list]
                    flat = torch.cat([gt.reshape(-1) for _, gt in bf16_g_list])
                    fp8_ag._post_reduce_bf16_d2h_offload(
                        flat,
                        [gt.shape for _, gt in bf16_g_list],
                        fps,
                        1,
                        r_stream,
                        grad_dtype=torch.bfloat16,
                        orig_dtype=torch.float32,
                    )
                for idx, gt in f32_pairs:
                    sp = grp.fsdp_params[idx].sharded_param
                    sp.grad = DTensor(gt.clone(), sp._spec, requires_grad=False)
            drain_async_cpu_grad_acc()
            with warnings.catch_warnings(record=True) as wrec:
                warnings.simplefilter("always")
                ref_multi.step()
                ref_multi.zero_grad(set_to_none=True)
                for sc in ref_scheds:
                    sc.step()
                assert not [w for w in wrec if "lr_scheduler.step()" in str(w.message)]
            drain_forward_pipelined_cpu_adamw(ref_multi)

            # --- Candidate: backward-overlapped CPU AdamW (layers 1 -> 0 during Backward!) ---
            b_stream = _FakeStream()
            with backward_overlapped_cpu_adamw_step(bwd_multi):
                for grp, bf16_g_list, f32_pairs in (
                    (bwd_groups[3], [(0, g_l1_exp_t)], []),
                    (bwd_groups[2], [], [(0, g_l1_norm_t), (1, g_l1_nc_t)]),
                    (bwd_groups[1], [(0, g_l0_exp_t)], []),
                    (bwd_groups[0], [(0, g_l0_dn_t)], [(1, g_l0_gate_t)]),
                ):
                    def _run_mock_pb(
                        _grp=grp, _bf16=bf16_g_list, _f32=f32_pairs
                    ) -> None:
                        if _bf16:
                            fps = [_grp.fsdp_params[idx] for idx, _ in _bf16]
                            flat = torch.cat([gt.reshape(-1) for _, gt in _bf16])
                            fp8_ag._post_reduce_bf16_d2h_offload(
                                flat,
                                [gt.shape for _, gt in _bf16],
                                fps,
                                1,
                                b_stream,
                                grad_dtype=torch.bfloat16,
                                orig_dtype=torch.float32,
                            )
                        for idx, gt in _f32:
                            sp = _grp.fsdp_params[idx].sharded_param
                            sp.grad = DTensor(gt.clone(), sp._spec, requires_grad=False)
                            _grp.fsdp_params[idx].grad_offload_event = _FakeEvent(tag=f"f32_{idx}")

                    _attach_post_backward_mock(grp, post_bwd_fn=_run_mock_pb)
                    fpg.FSDPParamGroup.post_backward(grp)
                    # Record persistent THP BF16 grad slot pointers right after post_backward!
                    for idx, _ in bf16_g_list:
                        sp = grp.fsdp_params[idx].sharded_param
                        assert sp.grad is None, "BF16-D2H param grad must be detached during backward"
                        slot = getattr(sp, "_fsdp2_cpu_bf16_grad_slot", None)
                        assert isinstance(slot, list) and len(slot) == 2
                        ptr = int(slot[0].data_ptr())
                        if step_idx == 0:
                            bwd_bf16_grad_ptrs_step0.append(ptr)
                        elif ptr in bwd_bf16_grad_ptrs_step0:
                            bwd_bf16_grad_reuse_hits += 1

                # Drain D2H before step (matching bench_veomni_train_standalone.py).
                drain_async_cpu_grad_acc()
                with warnings.catch_warnings(record=True) as wrec:
                    warnings.simplefilter("always")
                    bwd_multi.step()
                    bwd_multi.zero_grad(set_to_none=True)
                    for sc in bwd_scheds:
                        sc.step()
                    assert not [w for w in wrec if "lr_scheduler.step()" in str(w.message)]

            # Wait for all backward-overlapped units to finish and verify 0-ULP!
            drain_forward_pipelined_cpu_adamw(bwd_multi)
            assert not bwd_exec.has_bwd_stepped_params()

            # Verify GPU L2 invalidated while CPU L1 preserved on every step!
            for hk in bwd_hooks:
                assert hk._cache_valid is True
                assert hk._gpu_l2_valid is False

            # Verify ALL persistent THP BF16 grad slots were cleanly released (in_use == False)!
            for p in (bwd_ps[0], bwd_ps[1], bwd_ps[3]):
                slot = getattr(p, "_fsdp2_cpu_bf16_grad_slot", None)
                assert isinstance(slot, list) and slot[1] is False
                assert p.grad is None

            # Verify EXACT diff_bits == 0 parity across ALL 6 params, moments, steps, and FP8 L1 caches!
            owner_map = [
                (ref_opts[0], bwd_opts[0]),
                (ref_opts[1], bwd_opts[1]),
                (ref_opts[1], bwd_opts[1]),
                (ref_opts[0], bwd_opts[0]),
                (ref_opts[1], bwd_opts[1]),
                (ref_opts[2], bwd_opts[2]),
            ]
            for pidx, (rp, bp, (ro, bo)) in enumerate(zip(ref_ps, bwd_ps, owner_map)):
                assert diff_bits(bp._local_tensor, rp._local_tensor) == 0, (
                    f"step {step_idx} param {pidx} weight diff_bits != 0"
                )
                assert diff_bits(
                    bo.state[bp]["exp_avg"]._local_tensor,
                    ro.state[rp]["exp_avg"]._local_tensor,
                ) == 0, f"step {step_idx} param {pidx} exp_avg diff_bits != 0"
                assert diff_bits(
                    bo.state[bp]["exp_avg_sq"]._local_tensor,
                    ro.state[rp]["exp_avg_sq"]._local_tensor,
                ) == 0, f"step {step_idx} param {pidx} exp_avg_sq diff_bits != 0"
                assert torch.equal(bo.state[bp]["step"], ro.state[rp]["step"])
                assert float(bo.state[bp]["step"].item()) == float(step_idx + 1)
                if "max_exp_avg_sq" in ro.state[rp]:
                    assert diff_bits(
                        bo.state[bp]["max_exp_avg_sq"]._local_tensor,
                        ro.state[rp]["max_exp_avg_sq"]._local_tensor,
                    ) == 0
            for hidx, (rh, bh) in enumerate(zip(ref_hooks, bwd_hooks)):
                assert torch.equal(bh._cpu_cached_qdata_u8, rh._cpu_cached_qdata_u8), (
                    f"step {step_idx} hook {hidx} CPU L1 q_u8 mismatch"
                )
                assert torch.equal(bh._cpu_cached_tile_words, rh._cpu_cached_tile_words), (
                    f"step {step_idx} hook {hidx} CPU L1 tile_words mismatch"
                )

        assert len(bwd_bf16_grad_ptrs_step0) == 3
        assert bwd_bf16_grad_reuse_hits == 4 * 3, (
            f"Expected 100% THP BF16 grad slot reuse across steps 1..4, got {bwd_bf16_grad_reuse_hits}/12"
        )
        cfg_summary = summarize_cpu_offload_adamw_state_config(bwd_multi)
        # 5 units/step: l1_exp (BF16), l1_dn (FP32), l0_exp (BF16), plus mixed l0_dn (BF16 + FP32).
        assert cfg_summary["backward_overlapped_units"] == 5 * 5
        assert cfg_summary["backward_overlapped_params"] == 5 * 6
    finally:
        if ref_exec is not None:
            ref_exec.shutdown()
        if bwd_exec is not None:
            bwd_exec.shutdown()
        cpu_offloader.release_idle_buffers()
        fp8_ag.release_persistent_bf16_grad_buffers()
        offload_opt._get_fsdp_forward_tracker().reset()
        torch.set_num_threads(orig_threads)
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.trainer
@pytest.mark.contract
def test_backward_overlapped_cpu_adamw_true_overlap_and_priority_forward_order() -> None:
    """Prove layers finish AdamW DURING backward before opt.step(), and queued tail drains in Forward order."""
    install_fsdp2_forward_pipeline_patch()
    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()

    p0 = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    p1 = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    p2 = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    p3 = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    opt = torch.optim.AdamW([p3, p1, p0, p2], lr=1e-2, foreach=True)
    configure_cpu_offload_adamw(opt, forward_pipelined_step=True)
    ex = opt._cpu_offload_fwd_pipelined_executor
    ex._num_threads = 2

    g0 = _MockFsdpParamGroup("layer0", [p0])
    g1 = _MockFsdpParamGroup("layer1", [p1])
    g2 = _MockFsdpParamGroup("layer2", [p2])
    g3 = _MockFsdpParamGroup("layer3", [p3])
    gid_to_name = {id(g0): "layer0", id(g1): "layer1", id(g2): "layer2", id(g3): "layer3"}

    try:
        # Step 1 Forward discovers order: layer0 (0) -> layer1 (1) -> layer2 (2) -> layer3 (3).
        for g in (g0, g1, g2, g3):
            g.run_pre_forward()

        # Part A: Prove layer3 & layer2 COMPLETE AdamW during Backward BEFORE opt.step() is called!
        before3 = p3.detach().clone()
        before2 = p2.detach().clone()
        with backward_overlapped_cpu_adamw_step(opt):
            p3.grad = torch.ones_like(p3)
            cb3 = offload_opt._prepare_backward_overlapped_adamw_for_params([(p3, p3.grad)])
            assert cb3 is not None
            cb3[0]()

            p2.grad = torch.ones_like(p2)
            cb2 = offload_opt._prepare_backward_overlapped_adamw_for_params([(p2, p2.grad)])
            assert cb2 is not None
            cb2[0]()

            # Wait for layer3 & layer2 BEFORE layer1/layer0 backward or opt.step() even runs!
            ex._queue.join()
            assert not torch.equal(p3.detach(), before3), "layer3 must update during backward!"
            assert not torch.equal(p2.detach(), before2), "layer2 must update during backward!"
            assert float(opt.state[p3]["step"].item()) == 1.0
            assert float(opt.state[p2]["step"].item()) == 1.0

            # Now enqueue layer1 and leave layer0 for opt.step() to finish (hybrid tail).
            p1.grad = torch.ones_like(p1)
            cb1 = offload_opt._prepare_backward_overlapped_adamw_for_params([(p1, p1.grad)])
            assert cb1 is not None
            cb1[0]()
            p0.grad = torch.ones_like(p0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        drain_forward_pipelined_cpu_adamw(opt)
        for p in (p0, p1, p2, p3):
            assert float(opt.state[p]["step"].item()) == 1.0

        # Part B: Prove PriorityQueue drains remaining queued backward layers in FORWARD order (0->1->2)
        # AND opt.step() returns immediately without blocking on in-flight backward work!
        for g in (g0, g1, g2, g3):
            g.run_pre_forward()

        exec_order: list[str] = []
        l3_entered = threading.Event()
        l3_release = threading.Event()

        def _hook(gid: int) -> None:
            name = gid_to_name[gid]
            exec_order.append(name)
            if name == "layer3":
                l3_entered.set()
                assert l3_release.wait(timeout=5.0)

        ex._on_unit_start_hook = _hook

        with backward_overlapped_cpu_adamw_step(opt):
            # Backward produces layer3 first -> worker picks up layer3 and parks!
            p3.grad = torch.ones_like(p3)
            cb3 = offload_opt._prepare_backward_overlapped_adamw_for_params([(p3, p3.grad)])
            assert cb3 is not None
            cb3[0]()
            assert l3_entered.wait(timeout=5.0)

            # Backward continues fast: enqueues layer2, layer1, then layer0 while worker is busy on layer3.
            for p in (p2, p1, p0):
                p.grad = torch.ones_like(p)
                cb = offload_opt._prepare_backward_overlapped_adamw_for_params([(p, p.grad)])
                assert cb is not None
                cb[0]()

            # opt.step() MUST return immediately WITHOUT blocking on parked layer3!
            t0 = time.perf_counter()
            opt.step()
            opt.zero_grad(set_to_none=True)
            assert (time.perf_counter() - t0) < 0.2, "opt.step() must not block on in-flight bwd AdamW"

        l3_release.set()
        drain_forward_pipelined_cpu_adamw(opt)
        assert exec_order == ["layer3", "layer0", "layer1", "layer2"], (
            f"PriorityQueue must drain remaining queued layers in Forward Order [0, 1, 2], got {exec_order}"
        )
        for p in (p0, p1, p2, p3):
            assert float(opt.state[p]["step"].item()) == 2.0
    finally:
        ex._on_unit_start_hook = None
        ex.shutdown()
        tracker.reset()


@pytest.mark.trainer
@pytest.mark.contract
def test_backward_overlapped_cpu_adamw_safety_guards_fallbacks_and_abort_recovery(
    monkeypatch,
) -> None:
    """Verify grad_accum>1, clip_grad_norm_, deferred_clip, enable/override, Pattern B, and on_abort."""
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg

    from invariant_kernel.integrations.veomni import fp8_all_gather as fp8_ag

    install_fsdp2_cpu_offload_opt()
    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
    monkeypatch.setattr(veomni_clip_mod, "get_device_type", lambda: "cpu")

    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()

    p0 = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    p1 = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    p_other = nn.Parameter(torch.ones((16,), dtype=torch.float32))
    opt = torch.optim.AdamW([p0, p1], lr=1e-2, foreach=True)
    opt_other = torch.optim.AdamW([p_other], lr=1e-2, foreach=True)
    configure_cpu_offload_adamw(opt, forward_pipelined_step=True)
    configure_cpu_offload_adamw(opt_other, forward_pipelined_step=True)
    ex = opt._cpu_offload_fwd_pipelined_executor
    ex._num_threads = 2
    ex_other = opt_other._cpu_offload_fwd_pipelined_executor
    ex_other._num_threads = 2

    g0 = _MockFsdpParamGroup("g0", [p0])
    g1 = _MockFsdpParamGroup("g1", [p1])
    g_other = _MockFsdpParamGroup("g_other", [p_other])
    extra_execs: list[_ForwardPipelinedCpuAdamWExecutor] = []
    cpu_offloader = fp8_ag._AsyncBf16GradOffloader(
        pool_size=2, queue_maxsize=2, pin_memory=False, num_threads=2
    )
    try:
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H", cpu_offloader)
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H_PID", os.getpid())

        for g in (g0, g1, g_other):
            g.run_pre_forward()

        # 1. Default OFF: never auto-enabled (grad_accum > 1 safe by default!).
        assert not ex.backward_overlap_enabled
        assert not offload_opt._has_active_backward_overlapped_cpu_adamw()
        p0.grad = torch.ones_like(p0)
        assert offload_opt._prepare_backward_overlapped_adamw_for_params([(p0, p0.grad)]) is None
        p0.grad.add_(torch.ones_like(p0))  # MB2 accumulation works untouched!
        opt.step()
        drain_forward_pipelined_cpu_adamw(opt)
        assert ex._bwd_overlapped_enqueued_units == 0

        # 2. Accidental grad_accum > 1 inside backward_overlapped_cpu_adamw_step fails closed!
        with pytest.raises(RuntimeError, match="grad_accum == 1"):
            with backward_overlapped_cpu_adamw_step(opt):
                p0.grad = torch.ones_like(p0)
                cb = offload_opt._prepare_backward_overlapped_adamw_for_params([(p0, p0.grad)])
                assert cb is not None
                cb[0]()
                # Second microbatch backward before opt.step() -> MUST raise RuntimeError!
                p0.grad = torch.ones_like(p0)
                offload_opt._prepare_backward_overlapped_adamw_for_params([(p0, p0.grad)])
        # Context __exit__ drained & cleaned up backward step state cleanly!
        assert not ex.has_bwd_stepped_params()
        assert not offload_opt._HAS_PENDING_BWD_STEPPED_PARAMS

        # 3. clip_grad_norm_ & VeOmni _local_pth_sum / _local_max fail closed after bwd-stepped params,
        #    while NOT false-positiving on an unrelated optimizer's params!
        with backward_overlapped_cpu_adamw_step(opt):
            p0.grad = torch.ones_like(p0)
            cb = offload_opt._prepare_backward_overlapped_adamw_for_params([(p0, p0.grad)])
            assert cb is not None
            cb[0]()

            # Unrelated optimizer's clip_grad_norm_ MUST succeed!
            p_other.grad = torch.ones_like(p_other)
            torch.nn.utils.clip_grad_norm_([p_other], max_norm=10.0)

            # Clipping opt's params MUST raise RuntimeError even with huge max_norm!
            with pytest.raises(RuntimeError, match="backward-overlapped CPU AdamW"):
                torch.nn.utils.clip_grad_norm_([p0, p1], max_norm=1e9)
            with pytest.raises(RuntimeError, match="backward-overlapped CPU AdamW"):
                veomni_clip_mod._local_pth_sum([p0, p1], 2.0)
            with pytest.raises(RuntimeError, match="backward-overlapped CPU AdamW"):
                veomni_clip_mod._local_max([p0, p1])

            # step(closure=...) after bwd-stepped params MUST also fail closed!
            with pytest.raises(RuntimeError, match="closure"):
                opt.step(lambda: torch.tensor(1.0))

        # 4. Persistent opt-in + deferred_cpu_grad_clip auto-disable + enabled=False override!
        res = enable_backward_overlapped_cpu_adamw(opt, enabled=True)
        assert res["enabled"] is True and res["previous"] is False
        assert ex.backward_overlap_enabled is True
        units_before = ex._bwd_overlapped_enqueued_units

        # Inside deferred_cpu_grad_clip, backward overlap automatically stays inactive!
        with deferred_cpu_grad_clip(opt):
            p0.grad = torch.full_like(p0, 3.0)
            p1.grad = torch.full_like(p1, 3.0)
            assert offload_opt._prepare_backward_overlapped_adamw_for_params([(p0, p0.grad)]) is None
            torch.nn.utils.clip_grad_norm_([p0, p1], max_norm=1.0)
            opt.step()
        drain_forward_pipelined_cpu_adamw(opt)
        assert ex._bwd_overlapped_enqueued_units == units_before

        # enabled=False context temporarily suppresses persistent backward overlap!
        with backward_overlapped_cpu_adamw_step(opt, enabled=False):
            p0.grad = torch.ones_like(p0)
            assert offload_opt._prepare_backward_overlapped_adamw_for_params([(p0, p0.grad)]) is None
            opt.zero_grad(set_to_none=True)

        # Persistent mode active outside suppression -> overlaps cleanly!
        p0.grad = torch.ones_like(p0)
        cb_p = offload_opt._prepare_backward_overlapped_adamw_for_params([(p0, p0.grad)])
        assert cb_p is not None
        cb_p[0]()
        # zero_grad() directly without step() drains & resets backward state cleanly!
        opt.zero_grad(set_to_none=True)
        assert not ex.has_bwd_stepped_params()
        assert ex._bwd_overlapped_enqueued_units == units_before + 1

        res_off = enable_backward_overlapped_cpu_adamw(opt, enabled=False)
        assert res_off["enabled"] is False and res_off["previous"] is True

        # 5. Pattern B: backward inside `with`, opt.step() right AFTER exiting `with`!
        before_b = p1.detach().clone()
        with backward_overlapped_cpu_adamw_step(opt):
            p1.grad = torch.ones_like(p1)
            cb_b = offload_opt._prepare_backward_overlapped_adamw_for_params([(p1, p1.grad)])
            assert cb_b is not None
            cb_b[0]()
        assert ex.has_bwd_stepped_params()
        opt.step()
        drain_forward_pipelined_cpu_adamw(opt)
        assert not ex.has_bwd_stepped_params()
        assert not torch.equal(p1.detach(), before_b)

        # 6. Safe fallbacks: reshard_after_backward=False, multi-use (_post_forward_indices > 1),
        #    multi-module (len(modules) > 1), optimizer step hooks, and grad_offload_event preservation!
        p_nr = nn.Parameter(torch.ones((16,), dtype=torch.float32))
        p_mu = nn.Parameter(torch.ones((16,), dtype=torch.float32))
        p_mm = nn.Parameter(torch.ones((16,), dtype=torch.float32))
        p_hk = nn.Parameter(torch.ones((16,), dtype=torch.float32))
        opt_fb = torch.optim.AdamW([p_nr, p_mu, p_mm], lr=1e-2, foreach=True)
        opt_hk = torch.optim.AdamW([p_hk], lr=1e-2, foreach=True)
        opt_hk.register_step_pre_hook(lambda _o, _a, _kw: None)
        configure_cpu_offload_adamw(opt_fb, forward_pipelined_step=True)
        configure_cpu_offload_adamw(opt_hk, forward_pipelined_step=True)
        extra_execs.extend(
            [opt_fb._cpu_offload_fwd_pipelined_executor, opt_hk._cpu_offload_fwd_pipelined_executor]
        )

        g_nr = _MockFsdpParamGroup("nr", [p_nr], reshard_after_backward=False)
        g_mu = _MockFsdpParamGroup("mu", [p_mu])
        g_mu._post_forward_indices = [0, 1]
        g_mm = _MockFsdpParamGroup("mm", [p_mm])
        g_mm.modules = [object(), object()]
        g_hk = _MockFsdpParamGroup("hk", [p_hk])
        for g in (g_nr, g_mu, g_mm, g_hk):
            g.run_pre_forward()

        with backward_overlapped_cpu_adamw_step(opt_fb), backward_overlapped_cpu_adamw_step(opt_hk):
            for p in (p_nr, p_mu, p_mm, p_hk):
                p.grad = torch.ones_like(p)
                assert offload_opt._prepare_backward_overlapped_adamw_for_params([(p, p.grad)]) is None
                assert p.grad is not None

            # Verify patched post_backward preserves fp.grad_offload_event when param is NOT accepted!
            orig_pb = fpg.FSDPParamGroup.post_backward._original_post_backward
            ev_keep = _FakeEvent(tag="keep_me")

            def _pb_shim(self_grp, *args, **kwargs):
                if getattr(self_grp, "_is_keep_test", False):
                    self_grp.fsdp_params[0].sharded_param.grad = torch.ones_like(p_hk)
                    self_grp.fsdp_params[0].grad_offload_event = ev_keep
                    return None
                return orig_pb(self_grp, *args, **kwargs)

            monkeypatch.setattr(fpg.FSDPParamGroup, "post_backward", _pb_shim)
            install_fsdp2_forward_pipeline_patch()
            p_hk.grad = None
            g_hk.reduce_grads = True
            g_hk.all_reduce_grads = True
            g_hk.modules = [object()]
            g_hk._post_forward_indices = [0]
            g_hk._is_keep_test = True
            fpg.FSDPParamGroup.post_backward(g_hk)
            assert g_hk.fsdp_params[0].grad_offload_event is ev_keep
            assert p_hk.grad is not None

        # 7. D2H error injection -> on_abort releases event, FP8 pending flag, & THP grad slot cleanly!
        p_err = nn.Parameter(torch.randn((128, 256), dtype=torch.float32))
        opt_err = torch.optim.AdamW([p_err], lr=1e-2, foreach=True)
        configure_cpu_offload_adamw(opt_err, forward_pipelined_step=True, state_dtype=torch.bfloat16)
        ex_err = opt_err._cpu_offload_fwd_pipelined_executor
        ex_err._num_threads = 2
        extra_execs.append(ex_err)

        hk_err = fp8_ag._Glm5Fp8AllGatherHook(
            param_name="err.w",
            orig_shape=(128, 256),
            shard_dim=0,
            gpu_fp8_cache=False,
            offload_to_cpu=True,
            device=torch.device("cpu"),
            cpu_fp8_cache=True,
            gpu_l2_cache=True,
        )
        hk_err.fill_cpu_cache_from_local_cpu(p_err.detach(), num_threads=2)
        setattr(p_err, "_glm5_fp8_ag_hook", hk_err)

        g_err = _MockFsdpParamGroup("err_grp", [p_err])
        g_err.fsdp_params = [_make_mock_bf16_fsdp_param(p_err)]
        g_err.run_pre_forward()

        class _FailingStream(_FakeStream):
            def record_event(self) -> _FakeEvent:
                return _FakeEvent(error=RuntimeError("simulated D2H failure"))

        with pytest.raises(RuntimeError, match="simulated D2H failure"):
            with backward_overlapped_cpu_adamw_step(opt_err):
                flat_g = torch.randn((128 * 256,), dtype=torch.bfloat16)
                fp8_ag._post_reduce_bf16_d2h_offload(
                    flat_g,
                    [torch.Size((128, 256))],
                    g_err.fsdp_params,
                    1,
                    _FailingStream(),
                    grad_dtype=torch.bfloat16,
                    orig_dtype=torch.float32,
                )
                drain_async_cpu_grad_acc()

        # After D2H abort: NO deadlock on pre_forward, _cpu_writeback_pending cleared, THP slot free!
        assert hk_err._cpu_writeback_pending is False
        assert hk_err._cache_valid is False
        slot_err = getattr(p_err, "_fsdp2_cpu_bf16_grad_slot", None)
        assert isinstance(slot_err, list) and slot_err[1] is False
        assert not ex_err.has_bwd_stepped_params()
        g_err.run_pre_forward()  # Must return immediately (never deadlock!)

        # Subsequent clean step recovers 100%!
        before_rec = p_err.detach().clone()
        with backward_overlapped_cpu_adamw_step(opt_err):
            flat_g2 = torch.randn((128 * 256,), dtype=torch.bfloat16)
            fp8_ag._post_reduce_bf16_d2h_offload(
                flat_g2,
                [torch.Size((128, 256))],
                g_err.fsdp_params,
                1,
                _FakeStream(),
                grad_dtype=torch.bfloat16,
                orig_dtype=torch.float32,
            )
            drain_async_cpu_grad_acc()
            opt_err.step()
        drain_forward_pipelined_cpu_adamw(opt_err)
        assert not torch.equal(p_err.detach(), before_rec)
        assert hk_err._cache_valid is True
    finally:
        ex.shutdown()
        ex_other.shutdown()
        for e in extra_execs:
            e.shutdown()
        cpu_offloader.release_idle_buffers()
        fp8_ag.release_persistent_bf16_grad_buffers()
        tracker.reset()


@pytest.mark.trainer
@pytest.mark.contract
def test_backward_overlapped_cpu_adamw_audit_race_veomni_clip_pattern_b_and_partial_abort(
    monkeypatch,
) -> None:
    """Anti-regression for post_backward/BF16-D2H race, VeOmni clip_grad_norm bypass, Pattern-B MB2, & partial commit abort."""
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg

    from invariant_kernel.integrations.veomni import fp8_all_gather as fp8_ag

    install_fsdp2_cpu_offload_opt()
    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()

    cpu_offloader = fp8_ag._AsyncBf16GradOffloader(
        pool_size=4, queue_maxsize=3, pin_memory=False, num_threads=2
    )
    p_unreg = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    p_tagged = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    p_veomni = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    p_pb = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    p_j0 = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))
    p_j1 = nn.Parameter(torch.ones((16, 16), dtype=torch.float32))

    opt = torch.optim.AdamW(
        [p_unreg, p_tagged, p_veomni, p_pb, p_j0, p_j1], lr=1e-2, foreach=True
    )
    configure_cpu_offload_adamw(opt, forward_pipelined_step=True)
    ex = opt._cpu_offload_fwd_pipelined_executor
    ex._num_threads = 2

    try:
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H", cpu_offloader)
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H_PID", os.getpid())

        # 1a. Unregistered group during post_backward MUST register BEFORE orig_post_backward
        #     so _post_reduce_bf16_d2h_offload hands it off via on_complete (waits for D2H!)
        #     rather than letting post_backward steal an in-flight BF16-D2H buffer.
        d2h_release = threading.Event()
        d2h_entered = threading.Event()

        class _GatedEvent:
            def synchronize(self) -> None:
                d2h_entered.set()
                assert d2h_release.wait(timeout=5.0)

        class _GatedStream(_FakeStream):
            def record_event(self) -> Any:
                return _GatedEvent()

        g_unreg = _MockFsdpParamGroup("unreg_bf16", [p_unreg])
        g_unreg.fsdp_params = [_make_mock_bf16_fsdp_param(p_unreg)]
        # Deliberately DO NOT call g_unreg.run_pre_forward() so tracker lacks p_unreg!
        assert tracker.get_param_group(p_unreg) is None

        patched_pb = fpg.FSDPParamGroup.post_backward
        orig_pb_real = patched_pb._original_post_backward

        def _dispatch_pb(self_grp, *args, **kwargs):
            fn = getattr(self_grp, "_mock_post_bwd_fn", None)
            if callable(fn):
                return fn()
            return orig_pb_real(self_grp, *args, **kwargs)

        monkeypatch.setattr(fpg.FSDPParamGroup, "post_backward", _dispatch_pb)
        install_fsdp2_forward_pipeline_patch()

        g_unreg_val = torch.full((16, 16), 2.0, dtype=torch.bfloat16)

        def _run_bf16_pb() -> None:
            fp8_ag._post_reduce_bf16_d2h_offload(
                g_unreg_val.reshape(-1),
                [g_unreg_val.shape],
                g_unreg.fsdp_params,
                1,
                _GatedStream(),
                grad_dtype=torch.bfloat16,
                orig_dtype=torch.float32,
            )

        _attach_post_backward_mock(g_unreg, post_bwd_fn=_run_bf16_pb)
        before_unreg = p_unreg.detach().clone()
        units_before = ex._bwd_overlapped_enqueued_units
        with backward_overlapped_cpu_adamw_step(opt):
            fpg.FSDPParamGroup.post_backward(g_unreg)
            # D2H worker is gated; AdamW unit MUST NOT have been enqueued prematurely by post_backward!
            assert d2h_entered.wait(timeout=5.0)
            assert ex._bwd_overlapped_enqueued_units == units_before
            assert torch.equal(p_unreg.detach(), before_unreg)
            d2h_release.set()
            drain_async_cpu_grad_acc()
            assert ex._bwd_overlapped_enqueued_units == units_before + 1
            opt.step()
            opt.zero_grad(set_to_none=True)
        drain_forward_pipelined_cpu_adamw(opt)
        assert not torch.equal(p_unreg.detach(), before_unreg)

        # 1b. Defense-in-depth: a fresh grad tagged _glm5_bf16_d2h_async=True MUST be skipped by
        #     _patched_post_backward even if left non-None!
        g_tagged = _MockFsdpParamGroup("tagged_bf16", [p_tagged])
        g_tagged.fsdp_params = [_make_mock_bf16_fsdp_param(p_tagged)]
        g_tagged.run_pre_forward()

        def _run_tagged_pb() -> None:
            t_grad = torch.ones_like(p_tagged)
            t_grad._glm5_bf16_d2h_async = True
            p_tagged.grad = t_grad

        _attach_post_backward_mock(g_tagged, post_bwd_fn=_run_tagged_pb)
        units_before_tag = ex._bwd_overlapped_enqueued_units
        with backward_overlapped_cpu_adamw_step(opt):
            fpg.FSDPParamGroup.post_backward(g_tagged)
            assert p_tagged.grad is not None
            assert ex._bwd_overlapped_enqueued_units == units_before_tag
            opt.zero_grad(set_to_none=True)

        # 2. VeOmni clip_grad_norm (_cpu_offload_fsdp2_clip_grad_norm & extra_parallel_fsdp2_clip_grad_norm)
        #    MUST fail closed even when ALL backward-stepped params already have p.grad is None!
        g_veomni = _MockFsdpParamGroup("veomni_clip", [p_veomni])
        g_veomni.run_pre_forward()

        class _MockCpuOffloadModel(nn.Module):
            def __init__(self, param: nn.Parameter) -> None:
                super().__init__()
                self.w = param
                self._fsdp_cpu_offload_enabled = True

        class _MockEpModel(nn.Module):
            def __init__(self, param: nn.Parameter) -> None:
                super().__init__()
                self.w = param
                self._extra_parallel_param_groups = {"ep": [param], "non_extra_parallel": []}

        with backward_overlapped_cpu_adamw_step(opt):
            p_veomni.grad = torch.ones_like(p_veomni)
            cb_v = offload_opt._prepare_backward_overlapped_adamw_for_params(
                [(p_veomni, p_veomni.grad)]
            )
            assert cb_v is not None
            cb_v[0]()
            assert p_veomni.grad is None

            with pytest.raises(RuntimeError, match="backward-overlapped CPU AdamW"):
                veomni_clip_mod.clip_grad_norm(_MockCpuOffloadModel(p_veomni), 1.0)
            with pytest.raises(RuntimeError, match="backward-overlapped CPU AdamW"):
                veomni_clip_mod.clip_grad_norm(_MockEpModel(p_veomni), 1.0)
            opt.zero_grad(set_to_none=True)

        # 3. Pattern B accidental MB2 outside `with backward_overlapped_cpu_adamw_step` MUST fail
        #    closed inside opt.step() rather than silently double-stepping p_pb!
        g_pb = _MockFsdpParamGroup("pattern_b_mb2", [p_pb])
        g_pb.run_pre_forward()
        with backward_overlapped_cpu_adamw_step(opt):
            p_pb.grad = torch.ones_like(p_pb)
            cb_pb = offload_opt._prepare_backward_overlapped_adamw_for_params([(p_pb, p_pb.grad)])
            assert cb_pb is not None
            cb_pb[0]()
        assert ex.has_bwd_stepped_params()
        # Simulate accidental MB2 outside the context manager before opt.step():
        p_pb.grad = torch.ones_like(p_pb)
        with pytest.raises(RuntimeError, match="grad_accum == 1"):
            opt.step()
        assert not ex.has_bwd_stepped_params()
        assert float(opt.state[p_pb]["step"].item()) == 1.0, "MB2 must not double-step p_pb!"
        opt.zero_grad(set_to_none=True)

        # 4. Partial _on_commit enqueue failure: already-enqueued job 0 runs to completion cleanly,
        #    while un-enqueued job 1 is aborted cleanly without deadlocking pre_forward!
        g_j0 = _MockFsdpParamGroup("partial_j0", [p_j0])
        g_j1 = _MockFsdpParamGroup("partial_j1", [p_j1])
        g_j0.run_pre_forward()
        g_j1.run_pre_forward()

        real_put = ex._queue.put
        put_calls = [0]

        def _failing_second_put(item, *args, **kwargs):
            put_calls[0] += 1
            if put_calls[0] == 2:
                raise RuntimeError("simulated second put failure")
            return real_put(item, *args, **kwargs)

        with backward_overlapped_cpu_adamw_step(opt):
            p_j0.grad = torch.ones_like(p_j0)
            p_j1.grad = torch.ones_like(p_j1)
            cb_part = offload_opt._prepare_backward_overlapped_adamw_for_params(
                [(p_j0, p_j0.grad), (p_j1, p_j1.grad)]
            )
            assert cb_part is not None
            monkeypatch.setattr(ex._queue, "put", _failing_second_put)
            with pytest.raises(RuntimeError, match="simulated second put failure"):
                cb_part[0]()
            monkeypatch.setattr(ex._queue, "put", real_put)
            opt.zero_grad(set_to_none=True)

        # Both groups must return immediately on pre_forward (zero deadlock); j0 stepped, j1 aborted.
        g_j0.run_pre_forward()
        g_j1.run_pre_forward()
        assert float(opt.state[p_j0]["step"].item()) == 1.0
        assert p_j1 not in opt.state or float(opt.state[p_j1].get("step", torch.tensor(0.0)).item()) == 0.0
        assert not ex.has_bwd_stepped_params()
    finally:
        ex.shutdown()
        cpu_offloader.release_idle_buffers()
        fp8_ag.release_persistent_bf16_grad_buffers()
        tracker.reset()


@pytest.mark.trainer
@pytest.mark.contract
def test_backward_overlapped_cpu_adamw_cross_thread_autograd_and_multi_optimizer_wiring(
    monkeypatch,
) -> None:
    """Anti-regression: CUDA autograd runs post_backward on a worker thread (tid != main_tid).

    Mirrors ``bench_veomni_train_standalone.py`` wiring (``MultiOptimizer`` +
    ``configure_cpu_offload_adamw(..., state_dtype=bfloat16)`` +
    ``hook_optimizer_fp8_cache_invalidation`` + ``backward_overlapped_cpu_adamw_step``)
    and verifies:
    1. ``post_backward`` / ``_post_reduce_bf16_d2h_offload`` executing on a separate
       worker thread activates backward overlap (``bwd_overlapped_units > 0``,
       ``bwd_overlapped_params > 0``) with exact 0-ULP parity.
    2. Cross-thread ``deferred_cpu_grad_clip`` and ``enabled=False`` suppress overlap
       even when invoked on the worker thread.
    3. Multi-use FSDP group (``len(_post_forward_indices) == 2``) popped down to length 1
       by ``orig_post_backward`` before ``_post_reduce_bf16_d2h_offload`` is still skipped.
    """
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg

    from _shared.numerics import diff_bits
    from invariant_kernel.integrations.veomni import fp8_all_gather as fp8_ag

    install_fsdp2_cpu_offload_opt()
    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()

    cpu_offloader = fp8_ag._AsyncBf16GradOffloader(
        pool_size=4, queue_maxsize=3, pin_memory=False, num_threads=2
    )
    gen = torch.Generator().manual_seed(20261207)
    w_ep = torch.randn((2, 128, 256), generator=gen, dtype=torch.float32) * 0.2
    w_dn = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.2
    w_gate = torch.randn((8, 17), generator=gen, dtype=torch.float32) * 0.1

    def _build_bench_wired_multi():
        p_ep = nn.Parameter(w_ep.clone())
        p_dn = nn.Parameter(w_dn.clone())
        p_gate = nn.Parameter(w_gate.clone())

        hk = fp8_ag._Glm5Fp8AllGatherHook(
            param_name="layers.0.mlp.experts.gate_up_proj",
            orig_shape=tuple(p_ep.shape),
            shard_dim=1,
            gpu_fp8_cache=False,
            offload_to_cpu=True,
            device=torch.device("cpu"),
            cpu_fp8_cache=True,
            gpu_l2_cache=True,
        )
        hk.fill_cpu_cache_from_local_cpu(p_ep.detach(), num_threads=2)
        setattr(p_ep, "_glm5_fp8_ag_hook", hk)

        opt_ep = torch.optim.AdamW([p_ep], lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01, foreach=True)
        opt_dn = torch.optim.AdamW(
            [p_dn, p_gate], lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01, foreach=True
        )
        multi = SimpleNamespace(
            optimizers_dict={"ep": opt_ep, "non_extra_parallel": opt_dn},
            step=lambda: [o.step() for o in (opt_ep, opt_dn)],
            zero_grad=lambda: [o.zero_grad() for o in (opt_ep, opt_dn)],
        )
        configure_cpu_offload_adamw(
            multi,
            forward_pipelined_step=True,
            state_dtype=torch.bfloat16,
            fp32_state_param_ids={id(p_gate)},
        )
        ex = multi._cpu_offload_fwd_pipelined_executor
        ex._num_threads = 2

        model = nn.Module()
        model._glm5_fp8_ag_hooks = [hk]
        fp8_ag.hook_optimizer_fp8_cache_invalidation(multi, model, bf16_optimizer_states=True)

        g_ep = _MockFsdpParamGroup("ep_l0", [p_ep])
        g_dn = _MockFsdpParamGroup("dn_l0", [p_dn, p_gate])
        for g in (g_ep, g_dn):
            g.fsdp_params = [_make_mock_bf16_fsdp_param(fp.sharded_param) for fp in g.fsdp_params]
        return [p_ep, p_dn, p_gate], multi, ex, hk, [g_dn, g_ep]

    ref_ps, ref_multi, ref_ex, ref_hk, ref_groups = _build_bench_wired_multi()
    bwd_ps, bwd_multi, bwd_ex, bwd_hk, bwd_groups = _build_bench_wired_multi()

    def _run_on_autograd_worker_thread(fn: Callable[[], Any]) -> Any:
        main_tid = threading.get_ident()
        box: list[Any] = []
        err_box: list[BaseException] = []

        def _worker() -> None:
            try:
                assert threading.get_ident() != main_tid
                box.append(fn())
            except BaseException as exc:
                err_box.append(exc)

        t = threading.Thread(target=_worker, name="mock-cuda-autograd-thread")
        t.start()
        t.join(timeout=10.0)
        assert not t.is_alive()
        if err_box:
            raise err_box[0]
        return box[0] if box else None

    try:
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H", cpu_offloader)
        monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H_PID", os.getpid())

        patched_pb = fpg.FSDPParamGroup.post_backward
        orig_pb_real = patched_pb._original_post_backward

        def _dispatch_pb(self_grp, *args, **kwargs):
            fn = getattr(self_grp, "_mock_post_bwd_fn", None)
            if callable(fn):
                return fn()
            return orig_pb_real(self_grp, *args, **kwargs)

        monkeypatch.setattr(fpg.FSDPParamGroup, "post_backward", _dispatch_pb)
        install_fsdp2_forward_pipeline_patch()

        for step_idx in range(2):
            g_ep_val = torch.randn(w_ep.shape, generator=gen, dtype=torch.bfloat16) * 0.25
            g_dn_val = torch.randn(w_dn.shape, generator=gen, dtype=torch.bfloat16) * 0.25
            g_gate_val = torch.randn(w_gate.shape, generator=gen, dtype=torch.float32) * 0.1

            # Reference: standard forward-pipelined (no backward overlap).
            for g in ref_groups:
                g.run_pre_forward()
            fp8_ag._post_reduce_bf16_d2h_offload(
                g_ep_val.reshape(-1),
                [g_ep_val.shape],
                ref_groups[1].fsdp_params,
                1,
                _FakeStream(),
                grad_dtype=torch.bfloat16,
                orig_dtype=torch.float32,
            )
            fp8_ag._post_reduce_bf16_d2h_offload(
                g_dn_val.reshape(-1),
                [g_dn_val.shape],
                [ref_groups[0].fsdp_params[0]],
                1,
                _FakeStream(),
                grad_dtype=torch.bfloat16,
                orig_dtype=torch.float32,
            )
            ref_ps[2].grad = g_gate_val.clone()
            drain_async_cpu_grad_acc()
            ref_multi.step()
            ref_multi.zero_grad()

            # Candidate: exact bench_veomni_train_standalone wiring, with post_backward
            # executing on a separate CUDA-autograd-like worker thread!
            for g in bwd_groups:
                g.run_pre_forward()

            def _bwd_ep_pb() -> None:
                fp8_ag._post_reduce_bf16_d2h_offload(
                    g_ep_val.reshape(-1),
                    [g_ep_val.shape],
                    bwd_groups[1].fsdp_params,
                    1,
                    _FakeStream(),
                    grad_dtype=torch.bfloat16,
                    orig_dtype=torch.float32,
                )

            def _bwd_dn_pb() -> None:
                fp8_ag._post_reduce_bf16_d2h_offload(
                    g_dn_val.reshape(-1),
                    [g_dn_val.shape],
                    [bwd_groups[0].fsdp_params[0]],
                    1,
                    _FakeStream(),
                    grad_dtype=torch.bfloat16,
                    orig_dtype=torch.float32,
                )
                # Stock FP32 param delivered by post_backward after foreach_reduce.
                bwd_ps[2].grad = g_gate_val.clone()

            _attach_post_backward_mock(bwd_groups[1], post_bwd_fn=_bwd_ep_pb)
            _attach_post_backward_mock(bwd_groups[0], post_bwd_fn=_bwd_dn_pb)

            with backward_overlapped_cpu_adamw_step(bwd_multi):
                _run_on_autograd_worker_thread(
                    lambda: (
                        fpg.FSDPParamGroup.post_backward(bwd_groups[1]),
                        fpg.FSDPParamGroup.post_backward(bwd_groups[0]),
                    )
                )
                drain_async_cpu_grad_acc()
                bwd_multi.step()
                bwd_multi.zero_grad()

            drain_forward_pipelined_cpu_adamw(ref_multi)
            drain_forward_pipelined_cpu_adamw(bwd_multi)
            for idx, (pr, pb) in enumerate(zip(ref_ps, bwd_ps)):
                assert diff_bits(pr.detach(), pb.detach()) == 0, (
                    f"step={step_idx} param={idx} drifted under cross-thread backward overlap"
                )
            assert torch.equal(ref_hk._cpu_cached_qdata_u8, bwd_hk._cpu_cached_qdata_u8)
            assert torch.equal(ref_hk._cpu_cached_tile_words, bwd_hk._cpu_cached_tile_words)

        realized = summarize_cpu_offload_adamw_state_config(bwd_multi)
        assert realized["backward_overlapped_units"] >= 4
        assert realized["backward_overlapped_params"] == 6  # 3 params * 2 steps (100% coverage!)

        # Cross-thread deferred_cpu_grad_clip & enabled=False suppression under persistent opt-in.
        res_on = enable_backward_overlapped_cpu_adamw(bwd_multi, enabled=True)
        assert res_on["enabled"] is True
        try:
            with deferred_cpu_grad_clip(bwd_multi):
                bwd_ps[1].grad = torch.ones_like(bwd_ps[1])
                cb_sup = _run_on_autograd_worker_thread(
                    lambda: offload_opt._prepare_backward_overlapped_adamw_for_params(
                        [(bwd_ps[1], bwd_ps[1].grad)]
                    )
                )
                assert cb_sup is None
                bwd_ps[1].grad = None

            with backward_overlapped_cpu_adamw_step(bwd_multi, enabled=False):
                bwd_ps[1].grad = torch.ones_like(bwd_ps[1])
                cb_off = _run_on_autograd_worker_thread(
                    lambda: offload_opt._prepare_backward_overlapped_adamw_for_params(
                        [(bwd_ps[1], bwd_ps[1].grad)]
                    )
                )
                assert cb_off is None
                bwd_ps[1].grad = None
        finally:
            enable_backward_overlapped_cpu_adamw(bwd_multi, enabled=False)

        # Reused module guard: orig_post_backward pops _post_forward_indices from 2 -> 1
        # BEFORE calling _post_reduce_bf16_d2h_offload; _bwd_overlap_skip_in_pb MUST still skip!
        units_before_reuse = bwd_ex._bwd_overlapped_enqueued_units

        def _bwd_reused_pb() -> None:
            bwd_groups[1]._post_forward_indices.pop()
            assert len(bwd_groups[1]._post_forward_indices) == 1
            fp8_ag._post_reduce_bf16_d2h_offload(
                torch.ones(w_ep.shape, dtype=torch.bfloat16).reshape(-1),
                [w_ep.shape],
                bwd_groups[1].fsdp_params,
                1,
                _FakeStream(),
                grad_dtype=torch.bfloat16,
                orig_dtype=torch.float32,
            )

        _attach_post_backward_mock(bwd_groups[1], post_bwd_fn=_bwd_reused_pb)
        bwd_groups[1]._post_forward_indices = [0, 1]
        with backward_overlapped_cpu_adamw_step(bwd_multi):
            _run_on_autograd_worker_thread(lambda: fpg.FSDPParamGroup.post_backward(bwd_groups[1]))
            drain_async_cpu_grad_acc()
            assert bwd_ex._bwd_overlapped_enqueued_units == units_before_reuse
            assert bwd_ps[0].grad is not None
            bwd_multi.zero_grad()
        bwd_groups[1]._post_forward_indices = [0]
    finally:
        ref_ex.shutdown()
        bwd_ex.shutdown()
        cpu_offloader.release_idle_buffers()
        fp8_ag.release_persistent_bf16_grad_buffers()
        tracker.reset()


@pytest.mark.trainer
@pytest.mark.contract
def test_empty_local_cpu_shard_backward_overlap_no_drain_and_step_parity() -> None:
    """Zero-element FSDP2 CPU shards (e.g. dim0 < fsdp_size on high ranks) never trigger drain() in submit_step."""
    install_fsdp2_cpu_offload_opt()
    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()

    p_nonempty = nn.Parameter(torch.randn((16, 32), dtype=torch.float32))
    p_empty_tracked = nn.Parameter(torch.empty((0, 32), dtype=torch.float32))
    p_empty_untracked = nn.Parameter(torch.empty((0, 16), dtype=torch.float32))

    opt = torch.optim.AdamW([p_nonempty, p_empty_tracked], lr=1e-2)
    configure_cpu_offload_adamw(opt, forward_pipelined_step=True)
    ex = opt._cpu_offload_fwd_pipelined_executor
    ex._num_threads = 2

    opt_sync = torch.optim.AdamW([p_empty_untracked], lr=1e-2)
    configure_cpu_offload_adamw(opt_sync, forward_pipelined_step=True)
    ex_sync = opt_sync._cpu_offload_fwd_pipelined_executor
    ex_sync._num_threads = 2

    try:
        # Eligibility must accept matching 0-element CPU shards and reject mismatched numel.
        pg = opt.param_groups[0]
        assert offload_opt._is_cpu_fused_param_and_grad_eligible(
            pg, p_empty_tracked, torch.empty((0, 32), dtype=torch.float32)
        ) is not None
        assert offload_opt._is_cpu_fused_param_and_grad_eligible(
            pg, p_empty_tracked, torch.ones((1, 32), dtype=torch.float32)
        ) is None

        grp = _MockFsdpParamGroup("layer0_fp32", [p_nonempty, p_empty_tracked])
        grp.run_pre_forward()

        drain_calls_in_submit = [0]
        in_submit = [False]
        orig_drain = ex.drain
        orig_submit = ex.submit_step

        def _spy_drain(*args: Any, **kwargs: Any) -> Any:
            if in_submit[0]:
                drain_calls_in_submit[0] += 1
            return orig_drain(*args, **kwargs)

        def _spy_submit(*args: Any, **kwargs: Any) -> Any:
            in_submit[0] = True
            try:
                return orig_submit(*args, **kwargs)
            finally:
                in_submit[0] = False

        ex.drain = _spy_drain  # type: ignore[method-assign]
        ex.submit_step = _spy_submit  # type: ignore[method-assign]

        for step_idx in (1, 2):
            with backward_overlapped_cpu_adamw_step(opt):
                p_nonempty.grad = torch.ones_like(p_nonempty)
                p_empty_tracked.grad = torch.empty((0, 32), dtype=torch.float32)
                cb = offload_opt._prepare_backward_overlapped_adamw_for_params(
                    [(p_nonempty, p_nonempty.grad, ()), (p_empty_tracked, p_empty_tracked.grad, ())],
                    tracker=tracker,
                )
                assert cb is not None
                assert p_nonempty.grad is None
                assert p_empty_tracked.grad is None
                on_commit, _on_abort = cb
                on_commit()
                opt.step()

            assert drain_calls_in_submit[0] == 0
            orig_drain()
            assert float(opt.state[p_nonempty]["step"].item()) == float(step_idx)
            assert float(opt.state[p_empty_tracked]["step"].item()) == float(step_idx)
            assert tuple(opt.state[p_empty_tracked]["exp_avg"].shape) == (0, 32)
            assert tuple(opt.state[p_empty_tracked]["exp_avg_sq"].shape) == (0, 32)

        # Untracked (non-FSDP2) empty CPU shard in non-overlapped submit_step also steps cleanly.
        p_empty_untracked.grad = torch.empty((0, 16), dtype=torch.float32)
        opt_sync.step()
        assert p_empty_untracked.grad is None
        assert float(opt_sync.state[p_empty_untracked]["step"].item()) == 1.0
    finally:
        ex.shutdown()
        ex_sync.shutdown()
        tracker.reset()


def test_batched_ready_spec_bwd_commit_o1_locks_and_0ulp_parity() -> None:
    """Verify ready speculative-backward commits use O(1) lock acquisitions and 0-ULP swap parity."""
    import threading
    from types import SimpleNamespace

    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
        _ForwardPipelinedCpuAdamWExecutor,
        _SpeculativeParamJob,
        _snapshot_param_group_hyperparams,
    )

    class _CountingLock:
        def __init__(self) -> None:
            self._inner = threading.RLock()
            self.acquires = 0

        def __enter__(self) -> bool:
            self.acquires += 1
            return self._inner.__enter__()

        def __exit__(self, *args) -> bool | None:
            return self._inner.__exit__(*args)

    class _FakeFp8Hook:
        def __init__(self) -> None:
            self.committed: list[torch.Tensor] = []
            self.aborted = 0

        def commit_cpu_fp8_writeback(self, t: torch.Tensor) -> None:
            self.committed.append(t)

        def abort_cpu_fp8_writeback(self) -> None:
            self.aborted += 1

    def _run_case(n_params: int) -> int:
        torch.manual_seed(1234 + n_params)
        params = [
            torch.nn.Parameter(torch.randn(16, 16, dtype=torch.float32)) for _ in range(n_params)
        ]
        opt = torch.optim.AdamW(
            params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True
        )
        for p in params:
            opt.state[p] = {
                "step": torch.tensor(1.0, dtype=torch.float32),
                "exp_avg": torch.randn_like(p),
                "exp_avg_sq": torch.rand_like(p) + 0.1,
            }
            p.grad = torch.randn_like(p)

        exec_obj = _ForwardPipelinedCpuAdamWExecutor(opt, enabled=True)
        counting_lock = _CountingLock()
        exec_obj._lock = counting_lock  # type: ignore[assignment]

        pg = opt.param_groups[0]
        hparams = _snapshot_param_group_hyperparams(pg)
        expected_out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        hooks: list[_FakeFp8Hook] = []

        for p in params:
            st = opt.state[p]
            p_out = p.detach().clone() + 0.25
            m_out = st["exp_avg"].clone() * 0.9
            v_out = st["exp_avg_sq"].clone() * 0.999
            expected_out.append((p_out.clone(), m_out.clone(), v_out.clone()))
            hook = _FakeFp8Hook()
            hooks.append(hook)
            pid = id(p)
            grp = SimpleNamespace(reshard_after_backward=True)
            job = _SpeculativeParamJob(
                pid=pid,
                gid=id(grp),
                group=grp,
                fsdp_param=None,
                fp8_hook=hook,
                leaf_opt=opt,
                pg=pg,
                param=p,
                local_p_in=p.detach(),
                local_g=p.grad,
                grad_ref=p.grad,
                local_m_in=st["exp_avg"],
                local_v_in=st["exp_avg_sq"],
                step_num_next=2,
                hparams=hparams,
                avx512_threads=1,
                p_out=p_out,
                m_out=m_out,
                v_out=v_out,
            )
            job.state = "ready"
            exec_obj._spec_jobs[pid] = job
            exec_obj._spec_shadow_pool[pid] = (p_out, m_out, v_out)

        counting_lock.acquires = 0
        try:
            exec_obj.submit_step(leaf_optimizers=[opt], fallback_leaves=[])
            submit_acquires = counting_lock.acquires
        finally:
            exec_obj.shutdown()

        assert exec_obj._spec_committed_params == n_params
        for p, (exp_p, exp_m, exp_v), hook in zip(params, expected_out, hooks):
            assert p.grad is None
            assert torch.equal(p.detach(), exp_p)
            assert torch.equal(opt.state[p]["exp_avg"], exp_m)
            assert torch.equal(opt.state[p]["exp_avg_sq"], exp_v)
            assert float(opt.state[p]["step"].item()) == 2.0
            assert len(hook.committed) == 1
            assert torch.equal(hook.committed[0], exp_p)
            assert hook.aborted == 0
        return submit_acquires

    acqs_4 = _run_case(4)
    acqs_16 = _run_case(16)
    assert acqs_4 == acqs_16
    assert acqs_16 <= 12


def test_small_fp32_cpu_grads_use_1_thread_and_exact_0ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _fast_local_pth_sum runs uncached small (<1M elems) FP32 CPU dots single-threaded."""
    import importlib
    from contextlib import contextmanager

    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
    offload_opt.install_fast_cpu_clip_grad_norm_patch()
    fast_pth = veomni_clip_mod._local_pth_sum

    scoped_calls: list[int | None] = []

    @contextmanager
    def _recording_scoped_threads(num_threads: int | None = None):
        scoped_calls.append(num_threads)
        prev = torch.get_num_threads()
        if num_threads is not None:
            torch.set_num_threads(max(1, int(num_threads)))
        try:
            yield
        finally:
            torch.set_num_threads(prev)

    monkeypatch.setattr(offload_opt, "_scoped_cpu_threads", _recording_scoped_threads)
    monkeypatch.setattr(veomni_clip_mod, "get_device_type", lambda: "cpu")

    torch.manual_seed(17)
    small_params: list[torch.nn.Parameter] = []
    ref_acc = 0.0
    for i in range(40):
        p = torch.nn.Parameter(torch.zeros((512 + i * 16,), dtype=torch.float32))
        p.grad = torch.randn_like(p)
        small_params.append(p)
        flat = p.grad.reshape(-1)
        ref_acc += float(torch.dot(flat, flat))

    big_p = torch.nn.Parameter(torch.zeros((1_200_000,), dtype=torch.float32))
    big_p.grad = torch.randn_like(big_p)
    cached_val = float(torch.dot(big_p.grad.reshape(-1), big_p.grad.reshape(-1)))
    offload_opt.record_cpu_grad_l2_sum_sq(big_p.grad, cached_val)
    ref_acc += cached_val

    try:
        res = fast_pth([*small_params, big_p], 2.0)
    finally:
        offload_opt.invalidate_cpu_grad_l2_sum_sq(big_p.grad)

    assert scoped_calls == [1]
    expected = torch.tensor(ref_acc, dtype=torch.float32)
    assert torch.equal(res, expected)

    scoped_calls.clear()
    uncached_big = torch.nn.Parameter(torch.zeros((1_200_000,), dtype=torch.float32))
    uncached_big.grad = torch.randn_like(uncached_big)
    res2 = fast_pth([small_params[0], uncached_big], 2.0)
    assert scoped_calls == [1, None]
    exp2 = torch.tensor(
        float(torch.dot(small_params[0].grad.reshape(-1), small_params[0].grad.reshape(-1)))
        + float(torch.dot(uncached_big.grad.reshape(-1), uncached_big.grad.reshape(-1))),
        dtype=torch.float32,
    )
    assert torch.allclose(res2, exp2, rtol=1e-6, atol=0.0)


def test_single_param_mb1_fp32_offload_populates_sum_sq_cache_and_skips_cpu_dot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified MB1 FP32 GPU->CPU path (len == 1) populates _CPU_GRAD_L2_SUM_SQ_CACHE
    so _fast_local_pth_sum hits 100% cache with zero CPU torch.dot calls."""
    import importlib
    from types import SimpleNamespace

    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
    offload_opt.install_fast_cpu_clip_grad_norm_patch()
    fast_pth = veomni_clip_mod._local_pth_sum
    offload_opt.invalidate_cpu_grad_l2_sum_sq(None)

    class _LocalEvent:
        pass

    class _LocalStream:
        def __init__(self) -> None:
            self.recorded_events: list[_LocalEvent] = []

        def record_event(self) -> _LocalEvent:
            ev = _LocalEvent()
            self.recorded_events.append(ev)
            return ev

    torch.manual_seed(29)
    reduce_out = torch.randn((512,), dtype=torch.float32)
    sharded_param = torch.nn.Parameter(torch.zeros((16, 32), dtype=torch.float32))
    sharded_param._post_accumulate_grad_hooks = {}

    fsdp_param = SimpleNamespace(
        offload_to_cpu=True,
        pin_memory=False,
        sharded_size=torch.Size((16, 32)),
        contiguous_sharded_stride=(32, 1),
        sharded_param=sharded_param,
        grad_offload_event=None,
        to_sharded_dtensor=lambda t: t,
    )
    stream = _LocalStream()
    post_ev = offload_opt._post_reduce_accumulate_async_cpu(
        reduce_output=reduce_out,
        padded_unsharded_sizes=[torch.Size((16, 32))],
        fsdp_params=[fsdp_param],
        world_size=1,
        post_reduce_stream=stream,
        allow_cpu_reduce_for_test=True,
    )
    assert post_ev in stream.recorded_events
    local_g = sharded_param.grad
    assert local_g is not None
    assert torch.equal(local_g, reduce_out.reshape(16, 32))

    cached = offload_opt.lookup_cpu_grad_l2_sum_sq(local_g)
    assert cached is not None
    sq_tensor, ready_ev = cached
    assert isinstance(sq_tensor, torch.Tensor)
    assert sq_tensor.dtype == torch.float64
    assert ready_ev in stream.recorded_events

    expected_f64 = float((reduce_out.double() ** 2).sum().item())
    assert sq_tensor.item() == pytest.approx(expected_f64, rel=1e-6, abs=0.0)

    monkeypatch.setattr(veomni_clip_mod, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(
        torch,
        "dot",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected CPU torch.dot rescan")),
    )
    try:
        res = fast_pth([sharded_param], 2.0)
    finally:
        offload_opt.invalidate_cpu_grad_l2_sum_sq(local_g)
    assert float(res.item()) == pytest.approx(expected_f64, rel=1e-6, abs=0.0)

    fresh_fp = SimpleNamespace(
        offload_to_cpu=True,
        sharded_param=SimpleNamespace(grad=None, _post_accumulate_grad_hooks={}),
    )
    hooked_fp = SimpleNamespace(
        offload_to_cpu=True,
        sharded_param=SimpleNamespace(grad=None, _post_accumulate_grad_hooks={0: lambda _p: None}),
    )
    assert offload_opt._is_param_flat_fp32_d2h_eligible(fresh_fp, torch.float32, "cuda") is True
    assert offload_opt._is_param_flat_fp32_d2h_eligible(hooked_fp, torch.float32, "cuda") is False





