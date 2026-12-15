# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU ordering/dispatch controls; CUDA CuMem and RL are separate probes."""
import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SOURCE = (Path(__file__).resolve().parents[2] / "src/invariant_kernel/integrations/verl/qwen3_8/lifecycle.py")
spec = importlib.util.spec_from_file_location("q38_lifecycle_test", SOURCE)
lifecycle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lifecycle)


class PublicationLifecycle(unittest.TestCase):
    def exercise(self, *, model="qwen4_exp", offload=False, free_cache=True,
                 backend="naive", args=(2,), kwargs=None, fail_cleanup=False,
                 fail_barrier=False, fail_publish=False):
        events = []

        class Worker:
            async def update_weights(self, *args, **kwargs):
                events.append(("publish", args, kwargs))
                if fail_publish:
                    raise RuntimeError("publish")
                return "native-result"

        Worker.update_weights.dispatch_marker = object()
        marker = Worker.update_weights.dispatch_marker
        lifecycle._patch_worker(Worker)
        wrapped = Worker.update_weights
        lifecycle._patch_worker(Worker)
        self.assertIs(Worker.update_weights, wrapped)
        self.assertIs(wrapped.dispatch_marker, marker)
        worker = Worker()
        worker.actor = NS(engine=NS(model_config=NS(hf_config=NS(model_type=model)),
                                   is_param_offload_enabled=offload,
                                   get_data_parallel_group=lambda: "dp32"))
        worker.config = NS(rollout=NS(free_cache_engine=free_cache,
                                     checkpoint_engine=NS(backend=backend)))

        def cleanup(*, force_sync):
            events.append(("cleanup", force_sync))
            if fail_cleanup:
                raise RuntimeError("cleanup")

        def barrier(*, group):
            events.append(("barrier", group))
            if fail_barrier:
                raise RuntimeError("barrier")

        with patch("verl.utils.memory_utils.aggressive_empty_cache", cleanup), patch("torch.distributed.barrier", barrier):
            if fail_cleanup or fail_barrier or fail_publish:
                with self.assertRaises(RuntimeError):
                    asyncio.run(worker.update_weights(*args, **(kwargs or {})))
            else:
                self.assertEqual(asyncio.run(worker.update_weights(*args, **(kwargs or {}))), "native-result")
        return events

    def test_cleanup_barrier_precede_native_publication(self):
        self.assertEqual(self.exercise(), [("cleanup", True), ("barrier", "dp32"), ("publish", (2,), {})])

    def test_other_models_unchanged(self):
        self.assertEqual(self.exercise(model="gemma4"), [("publish", (2,), {})])

    def test_parameter_offload_path_unchanged(self):
        self.assertEqual(self.exercise(offload=True), [("publish", (2,), {})])

    def test_no_sleep_path_unchanged(self):
        self.assertEqual(self.exercise(free_cache=False), [("publish", (2,), {})])

    def test_disaggregated_backend_unchanged(self):
        self.assertEqual(self.exercise(backend="nccl"), [("publish", (2,), {})])

    def test_positional_and_keyword_mode(self):
        self.assertEqual(self.exercise(args=(3, "naive"))[:2], [("cleanup", True), ("barrier", "dp32")])
        self.assertEqual(self.exercise(kwargs={"mode": "delta_sharded"}), [("publish", (2,), {"mode": "delta_sharded"})])

    def test_failed_cleanup_or_barrier_never_wakes(self):
        self.assertEqual(self.exercise(fail_cleanup=True), [("cleanup", True)])
        self.assertEqual(self.exercise(fail_barrier=True), [("cleanup", True), ("barrier", "dp32")])

    def test_publication_failure_propagates_without_moving_model(self):
        self.assertEqual(self.exercise(fail_publish=True)[:2], [("cleanup", True), ("barrier", "dp32")])


if __name__ == "__main__":
    unittest.main()
