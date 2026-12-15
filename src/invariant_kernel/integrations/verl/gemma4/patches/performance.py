# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native FSDP phase residency and invocation-owned frozen vision capture."""
from functools import wraps

from .common import _is_gemma4_config


def _gemma_engine(engine):
    return _is_gemma4_config(getattr(engine.model_config, "hf_config", None))


def _retain_actor(worker):
    engine = worker.actor.engine
    return (
        _gemma_engine(engine)
        and engine.is_param_offload_enabled
        and not engine.is_optimizer_offload_enabled
        and worker.config.rollout.free_cache_engine
        and worker.config.rollout.checkpoint_engine.backend == "naive"
    )


def _set_disable_auto_offload(data, tu) -> None:
    """Propagate ``disable_auto_offload=True`` across both V0 TensorDict and V1 TransferQueue metas."""
    if not isinstance(data, dict):
        try:
            extra_info = getattr(data, "extra_info", None)
        except (AttributeError, KeyError):
            extra_info = None
        if isinstance(extra_info, dict):
            extra_info["disable_auto_offload"] = True
            return
    tu.assign_non_tensor(data, disable_auto_offload=True)


def _patch_verl_gemma4_performance():
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine_workers import ActorRolloutRefWorker
    from verl.utils import tensordict_utils as tu

    body = FSDPEngine.forward_backward_batch
    if getattr(body, "_gemma4_performance_patched", False):
        return

    def _forward_only(args, kwargs):
        if "forward_only" in kwargs:
            return bool(kwargs["forward_only"])
        return bool(args[2]) if len(args) > 2 else False

    @wraps(body)
    def forward_backward(self, *args, **kwargs):
        # Scoring only. A training call ends in backward, whose native FSDP root
        # final callback runs post_backward for the frozen vision groups that
        # had no gradient and reshards them, so a capture taken by the first
        # micro-batch no longer describes the weights the next one would read.
        if not _gemma_engine(self) or not _forward_only(args, kwargs):
            return body(self, *args, **kwargs)
        from invariant_kernel.integrations.transformers.gemma4.vision_graph import vision_graph_scope
        with vision_graph_scope(self.module.model.vision_tower):
            return body(self, *args, **kwargs)

    forward_backward._gemma4_performance_patched = True
    FSDPEngine.forward_backward_batch = forward_backward

    old = ActorRolloutRefWorker.compute_log_prob
    update = ActorRolloutRefWorker.update_actor
    publish = ActorRolloutRefWorker.update_weights

    @wraps(old)
    def compute_log_prob(self, data):
        if not _retain_actor(self):
            return old(self, data)
        engine = self.actor.engine
        # Native eval still manages eval mode and root reshard. Keep its shard
        # on device across reference scoring and the following actor update.
        engine.to("cuda", model=True, optimizer=False, grad=False)
        _set_disable_auto_offload(data, tu)
        try:
            result = old(self, data)
        except BaseException:
            engine.to("cpu", model=True, optimizer=False, grad=False)
            self._gemma4_actor_resident = False
            raise
        self._gemma4_actor_resident = True
        return result

    @wraps(update)
    def update_actor(self, data):
        resident = getattr(self, "_gemma4_actor_resident", False)
        if resident:
            if not _retain_actor(self):
                raise RuntimeError("Gemma actor residency policy changed between scoring and update")
            _set_disable_auto_offload(data, tu)
        try:
            return update(self, data)
        except BaseException:
            if resident:
                self.actor.engine.to("cpu", model=True, optimizer=False, grad=False)
                self._gemma4_actor_resident = False
            raise

    @wraps(publish)
    async def update_weights(self, *args, **kwargs):
        # Native publication already orders weights wake -> shard publication
        # -> actor parameter offload -> empty_cache -> KV wake. Reuse that exact
        # ordering, including its mandatory final offload before the KV wake.
        try:
            return await publish(self, *args, **kwargs)
        except BaseException:
            if getattr(self, "_gemma4_actor_resident", False):
                self.actor.engine.to("cpu", model=True, optimizer=False, grad=False)
            raise
        finally:
            self._gemma4_actor_resident = False

    ActorRolloutRefWorker.compute_log_prob = compute_log_prob
    ActorRolloutRefWorker.update_actor = update_actor
    ActorRolloutRefWorker.update_weights = update_weights
