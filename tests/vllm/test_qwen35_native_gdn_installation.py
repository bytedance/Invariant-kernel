# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU V2 Model Runner hook checks, not native cache or model qualification."""
from contextlib import contextmanager
import gc
import sys
from types import ModuleType, SimpleNamespace
import weakref

import pytest

from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native
from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime as runtime
from invariant_kernel.kernels.gdn import batch_invariant as gdn_batch_invariant


@pytest.fixture
def runner_fixture(monkeypatch):
    events = []

    class RunnerV2:
        def __init__(self):
            self.compilation_config = SimpleNamespace(static_forward_context={
                "gdn": SimpleNamespace(_qwen35_native_pages=True),
            })
            self.model_config = SimpleNamespace(enable_cumem_allocator=False)
            self.model_state = SimpleNamespace()
            self.sampler = SimpleNamespace(clear=lambda: events.append("sampler_clear"))

        def profile_run(self):
            return "profile"

        def profile_cudagraph_memory(self):
            events.append("profile_cg")
            return 0

        def initialize_kv_cache(self):
            events.append("initialize")
            return "initialized"

        def execute_model(self, *args, **kwargs):
            return args

        def shutdown(self):
            return "shutdown"

    class Workspace:
        def __init__(self, runner):
            self.tails = {}
            self.cwy_tails = {}
            self.modules = {}
            self.step = {}

        def bind(self, runner):
            events.append("bind")

        def unbind(self):
            events.append("unbind")

        def reset(self):
            events.append("reset")

    class FakeGPUWorker:
        def __init__(self, runner):
            self.model_runner = runner

        def wake_up(self, tags=None):
            events.append(f"worker_wake:{tags}")
            return "awake"

    for pkg in ("vllm.v1.worker", "vllm.v1.worker.gpu"):
        if pkg not in sys.modules:
            m = ModuleType(pkg)
            m.__path__ = []
            monkeypatch.setitem(sys.modules, pkg, m)
    runner_module = ModuleType("vllm.v1.worker.gpu.model_runner")
    runner_module.GPUModelRunner = RunnerV2
    worker_module = ModuleType("vllm.v1.worker.gpu_worker")
    worker_module.Worker = FakeGPUWorker
    monkeypatch.setitem(sys.modules, runner_module.__name__, runner_module)
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    monkeypatch.setattr(native, "NativeGDNWorkspace", Workspace)
    monkeypatch.setattr(native, "_installed", False)
    monkeypatch.setattr(native, "_sampler_enabled", True)
    monkeypatch.setattr(runtime, "lift_gdn_batch_invariance_veto", lambda: None)
    monkeypatch.setattr(native, "lift_gdn_batch_invariance_veto", lambda: None)
    monkeypatch.setattr(native, "pin_gdn_v2_kernels", lambda: None)
    monkeypatch.setattr(gdn_batch_invariant, "pin_fla_autotune_configs", lambda: None)
    monkeypatch.setattr(gdn_batch_invariant, "pin_gdn_rmsnorm_rows_per_block", lambda: None)
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    return RunnerV2, FakeGPUWorker, events


@pytest.mark.parametrize("selection", [None, True, False])
def test_cache_hooks_retain_explicit_or_default_sampler_policy(runner_fixture, selection):
    runner_type, worker_type, events = runner_fixture
    options = {} if selection is None else {"install_sampler": selection}
    native.install_native_gdn_runtime(**options)
    installed = runner_type.initialize_kv_cache
    native.install_native_gdn_runtime(**options)
    assert runner_type.initialize_kv_cache is installed
    assert native._sampler_enabled is (True if selection is None else selection)

    runner = runner_type()
    assert runner.initialize_kv_cache() == "initialized"
    assert runner.model_state._qwen35_workspace is runner._qwen35_gdn_workspace
    assert runner.model_state._qwen35_runner is runner
    assert events == ["initialize", "bind"]

    worker = worker_type(runner)
    assert worker.wake_up(tags=["weights"]) == "awake"
    assert events == ["initialize", "bind", "worker_wake:['weights']"]
    assert worker.wake_up(tags=["kv_cache"]) == "awake"
    assert events == [
        "initialize",
        "bind",
        "worker_wake:['weights']",
        "worker_wake:['kv_cache']",
        "reset",
    ]

    assert runner.shutdown() == "shutdown"
    assert events[-2:] == ["sampler_clear", "unbind"]
    assert not hasattr(runner, "_qwen35_gdn_workspace")


@pytest.mark.parametrize("selection", [True, False])
def test_repeated_install_rejects_a_different_output_policy(runner_fixture, selection):
    runner_type, _, _ = runner_fixture
    native.install_native_gdn_runtime(install_sampler=selection)
    installed = runner_type.initialize_kv_cache
    with pytest.raises(RuntimeError, match="sampler selection changed"):
        native.install_native_gdn_runtime(install_sampler=not selection)
    assert runner_type.initialize_kv_cache is installed


@pytest.mark.parametrize("invalid", [0, 1, "false", None])
def test_sampler_selection_requires_a_real_boolean_before_any_patch(runner_fixture, invalid):
    runner_type, _, _ = runner_fixture
    original = runner_type.initialize_kv_cache
    with pytest.raises(TypeError, match="must be a bool"):
        native.install_native_gdn_runtime(install_sampler=invalid)
    assert runner_type.initialize_kv_cache is original
    assert not native._installed


def test_install_fails_closed_on_v1_model_runner_env_and_config(runner_fixture, monkeypatch):
    runner_type, _, _ = runner_fixture
    original = runner_type.initialize_kv_cache

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    with pytest.raises(RuntimeError, match="Model Runner V1"):
        native.install_native_gdn_runtime(install_sampler=False)
    assert runner_type.initialize_kv_cache is original
    assert not native._installed

    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER")
    native.install_native_gdn_runtime(install_sampler=False)
    runner = runner_type()
    runner.vllm_config = SimpleNamespace(use_v2_model_runner=False)
    with pytest.raises(RuntimeError, match="Model Runner V1"):
        runner.initialize_kv_cache()


@pytest.fixture
def pool_allocator(monkeypatch):
    class Pool:
        pass

    class Allocator:
        def __init__(self):
            self.current_tag = "default"
            self.allocator_and_pools = {}
            self.calls = []

        @contextmanager
        def use_memory_pool(self, *, tag):
            self.calls.append(tag)
            old_tag, self.current_tag = self.current_tag, tag
            data = Pool(), object()
            self.allocator_and_pools[tag] = data
            try:
                yield
            finally:
                self.current_tag = old_tag

    allocator = Allocator()
    module = ModuleType("vllm.device_allocator")
    module.get_mem_allocator_instance = lambda: allocator
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return allocator


def test_profiling_tail_pool_outlives_native_same_tag_replacement(runner_fixture, pool_allocator):
    runner_type, _, _ = runner_fixture
    native.install_native_gdn_runtime(install_sampler=False)
    runner = runner_type()
    runner.model_config.enable_cumem_allocator = True
    assert runner.profile_run() == "profile"
    original_pool = weakref.ref(pool_allocator.allocator_and_pools["kv_cache"][0])
    assert runner._qwen35_gdn_workspace._tail_allocator_pool is pool_allocator.allocator_and_pools["kv_cache"]
    with pool_allocator.use_memory_pool(tag="kv_cache"):
        if original_pool() is not None:
            gc.collect(0)
        assert original_pool() is not None
    assert runner.shutdown() == "shutdown"
    if original_pool() is not None:
        gc.collect(0)
    if original_pool() is not None:
        gc.collect()
    assert original_pool() is None


def test_workspace_reuses_active_native_kv_pool(runner_fixture, pool_allocator):
    runner_type, _, _ = runner_fixture
    native.install_native_gdn_runtime(install_sampler=False)
    runner = runner_type()
    runner.model_config.enable_cumem_allocator = True
    with pool_allocator.use_memory_pool(tag="kv_cache"):
        current = pool_allocator.allocator_and_pools["kv_cache"]
        assert runner.initialize_kv_cache() == "initialized"
        assert runner._qwen35_gdn_workspace._tail_allocator_pool is current
        assert pool_allocator.calls == ["kv_cache"]
