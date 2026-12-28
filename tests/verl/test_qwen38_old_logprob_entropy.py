# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU checks of the actual pinned VeRL V1 old-logprob/metric boundary."""
from types import SimpleNamespace

import pytest
import torch


def test_old_entropy_off_preserves_scores_and_actor_update(monkeypatch):
    pytest.importorskip("verl")
    from tensordict import TensorDict
    from omegaconf import OmegaConf
    from verl.trainer.ppo.v1 import trainer_base as v1_trainer_base
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker

    setup_worker()
    from invariant_kernel.integrations.verl.qwen3_8.old_logprob import install_optional_old_entropy

    trainer_cls = v1_trainer_base.PPOTrainer
    monkeypatch.setattr(trainer_cls, "_compute_old_log_prob", trainer_cls._compute_old_log_prob)
    actor_update = trainer_cls._update_actor
    install_optional_old_entropy()
    install_optional_old_entropy()
    assert trainer_cls._update_actor is actor_update

    store = {}

    class _Batch:
        def __init__(self, keys):
            self.keys = list(keys)
            self.partition_id = "train"
            self.extra_info = {}

        def __len__(self):
            return len(self.keys)

    class _FakeTQ:
        def kv_batch_get(self, *, keys, partition_id, select_fields):
            bucket = store[(tuple(keys), partition_id)]
            data = {k: bucket[k] for k in select_fields}
            first = next(iter(data.values()))
            return TensorDict(data, batch_size=[first.shape[0]])

        def kv_batch_put(self, *, keys, partition_id, fields):
            bucket = store.setdefault((tuple(keys), partition_id), {})
            for k, v in fields.items():
                bucket[k] = v
            return _Batch(keys)

    fake_tq = _FakeTQ()
    monkeypatch.setattr(v1_trainer_base, "tq", fake_tq)

    flags = []
    seq_rows = [
        torch.tensor([1, 2, 3, 4]),
        torch.tensor([5, 6, 7, 8, 9, 10]),
        torch.tensor([11, 12, 13]),
        torch.tensor([14, 15, 16, 17, 18]),
    ]
    resp_mask = torch.nested.nested_tensor(
        [
            torch.tensor([1, 1], dtype=torch.long),
            torch.tensor([1, 1, 1], dtype=torch.long),
            torch.tensor([1], dtype=torch.long),
            torch.tensor([1, 1], dtype=torch.long),
        ],
        layout=torch.jagged,
    )

    class Worker:
        def compute_log_prob(self, batch):
            enabled = batch.extra_info.get("calculate_entropy")
            flags.append(enabled)
            lp = torch.nested.nested_tensor(
                [r.float() / -10.0 for r in seq_rows], layout=torch.jagged
            )
            fields = {"log_probs": lp}
            if enabled:
                fields["entropy"] = torch.nested.nested_tensor(
                    [(r.float() / -10.0).abs() for r in seq_rows], layout=torch.jagged
                )
            fake_tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=fields)
            return batch

    def run(enabled):
        cfg = OmegaConf.create(
            {
                "algorithm": {},
                "actor_rollout_ref": {
                    "actor": {"loss_agg_mode": "token-mean", "loss_scale_factor": None},
                    "rollout": {"temperature": 1.0, "calculate_log_probs": False},
                },
                "qwen38_old_log_prob_calculate_entropy": enabled,
            }
        )
        trainer = SimpleNamespace(config=cfg, actor_rollout_wg=Worker())
        keys = ("k0", "k1", "k2", "k3")
        store[(keys, "train")] = {"response_mask": resp_mask}
        metrics = {}
        trainer_cls._compute_old_log_prob(trainer, _Batch(keys), metrics)
        saved = store[(keys, "train")]
        assert ("entropy" in saved) is enabled
        assert ("actor/entropy" in metrics) is enabled
        return saved["old_log_probs"].values().clone()

    enabled_lp, disabled_lp = run(True), run(False)
    assert flags == [True, False]
    assert torch.equal(enabled_lp, disabled_lp)
