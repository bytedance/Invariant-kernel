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
    configure_cpu_offload_adamw,
    deferred_cpu_grad_clip,
    drain_async_cpu_grad_acc,
    drain_forward_pipelined_cpu_adamw,
    install_fast_cpu_clip_grad_norm_patch,
    install_fsdp2_async_grad_acc_patch,
    install_fsdp2_cpu_offload_opt,
    install_fsdp2_forward_pipeline_patch,
    optimal_cpu_offload_threads,
    optimal_pipelined_cpu_adamw_threads,
    release_async_cpu_grad_acc_buffers,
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
    status = install_fast_cpu_clip_grad_norm_patch()
    assert status["torch_clip_grads_with_norm_patched"] is True

    veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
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
            SimpleNamespace(offload_to_cpu=offload_to_cpu, sharded_param=p) for p in params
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
