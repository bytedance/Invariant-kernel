# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Make entropy optional in the pinned VeRL V1 old-logprob phase only.

Keep native batching, scoring and training flow. The top-level Q38 config key
defaults to True for historical recipes; actor-update entropy is independent.
"""
from __future__ import annotations

from functools import wraps


def install_optional_old_entropy() -> None:
    from verl.trainer.ppo.v1 import trainer_base as v1_trainer_base

    trainer_cls = v1_trainer_base.PPOTrainer
    old = trainer_cls._compute_old_log_prob
    if getattr(old, "_qwen38_optional_old_entropy", False):
        return

    @wraps(old)
    def new_old(self, batch, metrics):
        if bool(self.config.get("qwen38_old_log_prob_calculate_entropy", True)):
            return old(self, batch, metrics)

        algo_cfg = getattr(self.config, "algorithm", None)
        rollout_corr_config = (
            algo_cfg.get("rollout_correction", None)
            if hasattr(algo_cfg, "get")
            else getattr(algo_cfg, "rollout_correction", None)
        )
        bypass_recomputing_logprobs = bool(
            rollout_corr_config
            and (
                rollout_corr_config.get("bypass_mode", False)
                if hasattr(rollout_corr_config, "get")
                else getattr(rollout_corr_config, "bypass_mode", False)
            )
        )
        if bypass_recomputing_logprobs:
            return old(self, batch, metrics)

        rollout_cfg = self.config.actor_rollout_ref.rollout
        batch.extra_info.update(
            {
                "calculate_entropy": False,
                "compute_loss": False,
                "temperature": rollout_cfg.temperature,
            }
        )
        output = self.actor_rollout_wg.compute_log_prob(batch)
        assert len(output) == len(batch)

        fields = ["log_probs", "response_mask"]
        calc_rollout_lp = bool(getattr(rollout_cfg, "calculate_log_probs", False))
        if calc_rollout_lp:
            fields.extend(["responses", "rollout_log_probs"])
        data = v1_trainer_base.tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=fields,
        )
        data["old_log_probs"] = v1_trainer_base.response_from_nested(
            data.pop("log_probs"), data["response_mask"]
        )
        batch = v1_trainer_base.tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=data.select("old_log_probs"),
        )
        if calc_rollout_lp:
            data_proto = v1_trainer_base.DataProto(batch=data.to_padded_tensor())
            metrics.update(v1_trainer_base.calculate_debug_metrics(data_proto))
        return batch

    new_old._qwen38_optional_old_entropy = True
    new_old._original_compute_old_log_prob = old
    trainer_cls._compute_old_log_prob = new_old
