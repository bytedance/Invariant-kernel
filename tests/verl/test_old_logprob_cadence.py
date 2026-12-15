# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU checks of the sparse old-logprob recompute cadence on the pinned VeRL trainer."""
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def trainer_api(monkeypatch):
    pytest.importorskip("verl")
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.tracking import Tracking

    # Restore whatever the test installs over the real class attributes.
    monkeypatch.setattr(RayPPOTrainer, "_compute_old_log_prob", RayPPOTrainer._compute_old_log_prob)
    monkeypatch.setattr(Tracking, "log", Tracking.log)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    return RayPPOTrainer, Tracking


def _batch(rollout):
    from verl import DataProto

    mask = torch.ones_like(rollout, dtype=torch.long)
    mask[:, -1] = 0
    return DataProto.from_dict({"rollout_log_probs": rollout.clone(), "response_mask": mask})


def test_recomputes_step_one_and_every_n_and_reuses_rollout_otherwise(trainer_api):
    from verl import DataProto
    from invariant_kernel.integrations.verl.old_logprob_cadence import install_old_logprob_cadence

    trainer_cls, tracking_cls = trainer_api
    calls, logged = [], {}

    def compute(self, batch):
        calls.append(self.global_steps)
        old = batch.batch["rollout_log_probs"].clone()
        return DataProto.from_dict({"old_log_probs": old, "entropys": torch.ones_like(old)}), 0.25

    trainer_cls._compute_old_log_prob = compute
    tracking_cls.log = lambda self, data, step, backend=None: logged.__setitem__(step, data)
    assert install_old_logprob_cadence() == 10
    assert install_old_logprob_cadence() == 10
    trainer, tracker = object.__new__(trainer_cls), object.__new__(tracking_cls)
    rollout = torch.randn(4, 6)
    for step in range(1, 22):
        trainer.global_steps = step
        batch = _batch(rollout)
        result, _ = trainer._compute_old_log_prob(batch)
        batch = batch.union(result)
        assert torch.equal(batch.batch["old_log_probs"], rollout)
        tracker.log({"actor/entropy": 1.0, "training/rollout_probs_diff_max": 0.0,
                     "rollout_corr/kl": 0.0, "perf/mfu/actor_infer": 0.25, "critic/score/mean": 2.0}, step)
    assert calls == [1, 10, 20]
    assert logged[3] == {"critic/score/mean": 2.0, "actor/old_log_prob_recomputed": 0}
    assert logged[10]["actor/entropy"] == 1.0
    assert logged[10]["actor/old_log_prob_recomputed"] == 1
    assert logged[10]["actor/old_vs_rollout_bitwise_mismatched_tokens"] == 0
    assert logged[10]["actor/old_vs_rollout_valid_tokens"] == 20


def test_recompute_step_stops_on_one_ulp_mismatch(trainer_api):
    from verl import DataProto
    from invariant_kernel.integrations.verl.old_logprob_cadence import install_old_logprob_cadence

    trainer_cls, _ = trainer_api

    def compute(self, batch):
        old = batch.batch["rollout_log_probs"].clone()
        old[0, 0] = torch.nextafter(old[0, 0], torch.tensor(0.0))
        return DataProto.from_dict({"old_log_probs": old}), 0.0

    trainer_cls._compute_old_log_prob = compute
    install_old_logprob_cadence(10)
    trainer = object.__new__(trainer_cls)
    trainer.global_steps = 10
    with pytest.raises(RuntimeError, match="differ bitwise"):
        trainer._compute_old_log_prob(_batch(torch.randn(4, 6) - 1))


def test_sparse_cadence_requires_batch_invariance():
    from invariant_kernel.integrations.verl.old_logprob_cadence import old_logprob_every

    assert old_logprob_every({"VLLM_BATCH_INVARIANT": "1"}) == 10
    assert old_logprob_every({}, every=1) == 1
    assert old_logprob_every({}, config={"old_logprob_every": 1}) == 1
    assert old_logprob_every({"VLLM_BATCH_INVARIANT": "1"}, config={"trainer": {"old_logprob_every": 5}}) == 5
    with pytest.raises(RuntimeError):
        old_logprob_every({})
    with pytest.raises(ValueError):
        old_logprob_every({"VLLM_BATCH_INVARIANT": "1"}, every=0)


def test_wraps_qwen38_optional_entropy_old_logprob(trainer_api):
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.utils import tensordict_utils as tu
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker
    setup_worker()
    from invariant_kernel.integrations.verl.qwen3_8.old_logprob import install_optional_old_entropy
    from invariant_kernel.integrations.verl.old_logprob_cadence import install_old_logprob_cadence

    trainer_cls, _ = trainer_api
    install_optional_old_entropy()

    class Worker:
        def compute_log_prob(self, data):
            ids = data["input_ids"]
            values = ids.values().float() / -10
            result = tu.get_tensordict({"log_probs": torch.nested.nested_tensor_from_jagged(values, ids.offsets())})
            tu.assign_non_tensor_data(result, "metrics", {"mfu": 0.25})
            return result

    ids = torch.tensor([[0, 1, 2, 3, 4, 0], [5, 6, 7, 8, 9, 10]])
    mask = ids.ne(0).long()
    base = dict(input_ids=ids, prompts=ids[:, :3], responses=ids[:, 3:], attention_mask=mask,
                response_mask=mask[:, 3:], position_ids=(mask.cumsum(-1) - 1).clamp_min(0))
    trainer = SimpleNamespace(
        config=OmegaConf.create({"actor_rollout_ref": {"actor": {}},
                                 "qwen38_old_log_prob_calculate_entropy": False}),
        actor_rollout_wg=Worker(), global_steps=1)
    # A batch-invariant rollout reports exactly what the Q38 actor path computes.
    rollout = trainer_cls._compute_old_log_prob(trainer, DataProto.from_dict(base))[0].batch["old_log_probs"]
    install_old_logprob_cadence(10)
    first, mfu = trainer_cls._compute_old_log_prob(trainer, DataProto.from_dict({**base, "rollout_log_probs": rollout}))
    assert mfu == 0.25 and "entropys" not in first.batch
    trainer.global_steps = 2
    second, mfu = trainer_cls._compute_old_log_prob(trainer, DataProto.from_dict({**base, "rollout_log_probs": rollout}))
    assert mfu == 0.0 and torch.equal(second.batch["old_log_probs"], first.batch["old_log_probs"])


def test_gemma4_task_runner_installs_cadence_after_model_patches(trainer_api, monkeypatch):
    from invariant_kernel.integrations.verl.gemma4 import task_runner
    from invariant_kernel.integrations.verl.gemma4.patches import orchestrator

    trainer_cls, _ = trainer_api
    order = []
    monkeypatch.setattr(orchestrator, "apply_gemma4_verl_patches", lambda: order.append("gemma4"))

    class Runner:
        def run(self, config):
            order.append(getattr(trainer_cls._compute_old_log_prob, "_old_logprob_every", None))
            return config

    task_runner.patch_gemma4_task_runner_bootstrap(Runner)
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"actor_rollout_ref": {"rollout": {"temperature": 1.0}}})
    assert Runner().run(cfg) is cfg
    assert order == ["gemma4", 10]
