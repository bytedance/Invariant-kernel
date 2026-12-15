# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Return idle trainer allocations before colocated vLLM remaps its weights."""
from functools import wraps

from invariant_kernel.integrations.verl._common import is_qwen4_family_config


def _patch_worker(worker_cls):
    original = worker_cls.update_weights
    if getattr(original, "_qwen38_pre_wake_cache_release", False):
        return

    @wraps(original)
    async def update_weights(self, *args, **kwargs):
        engine = self.actor.engine
        mode = kwargs.get("mode", args[1] if len(args) > 1 else "auto")
        if mode == "auto":
            mode = self.config.rollout.checkpoint_engine.backend
        if (is_qwen4_family_config(engine.model_config.hf_config)
                and not engine.is_param_offload_enabled
                and mode == "naive" and self.config.rollout.free_cache_engine):
            import torch.distributed as dist
            from verl.utils.memory_utils import aggressive_empty_cache

            # vLLM's CuMem remap cannot reclaim another process's allocator
            # cache. Native publication cleans only after resume(weights),
            # too late when model offload no longer empties the trainer cache.
            # This preserves live Parameters, optimizer state and HF providers.
            aggressive_empty_cache(force_sync=True)
            # A TP4 server can wake from one rank's request. All colocated
            # trainer ranks must finish releasing their caches first.
            dist.barrier(group=engine.get_data_parallel_group())
        return await original(self, *args, **kwargs)

    update_weights._qwen38_pre_wake_cache_release = True
    worker_cls.update_weights = update_weights


def install_qwen38_publication_lifecycle():
    from verl.workers.engine_workers import ActorRolloutRefWorker

    _patch_worker(ActorRolloutRefWorker)
