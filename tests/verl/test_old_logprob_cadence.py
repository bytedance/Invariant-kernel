# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU checks of the sparse old-logprob recompute cadence on the pinned VeRL V1 trainer."""
from types import SimpleNamespace

import pytest
import torch


class _FakeKVBatchMeta:
    def __init__(self, keys, partition_id="train"):
        self.keys = list(keys)
        self.partition_id = partition_id
        self.extra_info = {}

    def __len__(self):
        return len(self.keys)


class _FakeTQ:
    def __init__(self):
        self.store = {}

    def kv_batch_get(self, *, keys, partition_id, select_fields):
        from tensordict import TensorDict

        bucket = self.store[(tuple(keys), partition_id)]
        data = {k: bucket[k] for k in select_fields}
        first = next(iter(data.values()))
        batch_size = [first.shape[0]] if hasattr(first, "shape") else [len(keys)]
        return TensorDict(data, batch_size=batch_size)

    def kv_batch_put(self, *, keys, partition_id, fields):
        bucket = self.store.setdefault((tuple(keys), partition_id), {})
        for k, v in fields.items():
            bucket[k] = v
        return _FakeKVBatchMeta(keys, partition_id)


@pytest.fixture
def trainer_api(monkeypatch):
    pytest.importorskip("verl")
    from verl.trainer.ppo.v1 import trainer_base as v1_trainer_base
    from verl.utils.tracking import Tracking

    fake_tq = _FakeTQ()
    monkeypatch.setattr(v1_trainer_base, "tq", fake_tq)
    monkeypatch.setattr(
        v1_trainer_base.PPOTrainer,
        "_compute_old_log_prob",
        v1_trainer_base.PPOTrainer._compute_old_log_prob,
    )
    monkeypatch.setattr(Tracking, "log", Tracking.log)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    return v1_trainer_base.PPOTrainer, Tracking, fake_tq


def _seed_batch(fake_tq, rollout, *, keys=("k0", "k1", "k2", "k3")):
    mask = torch.ones_like(rollout, dtype=torch.long)
    mask[:, -1] = 0
    fake_tq.store[(tuple(keys), "train")] = {
        "rollout_log_probs": rollout.clone(),
        "response_mask": mask,
    }
    return _FakeKVBatchMeta(keys, "train")


def test_recomputes_step_one_and_every_n_and_reuses_rollout_otherwise(trainer_api):
    from invariant_kernel.integrations.verl.old_logprob_cadence import install_old_logprob_cadence

    trainer_cls, tracking_cls, fake_tq = trainer_api
    calls, logged = [], {}

    def compute(self, batch, metrics):
        calls.append(self.global_steps)
        data = fake_tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"]
        )
        old = data["rollout_log_probs"].clone()
        fake_tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields={"old_log_probs": old, "entropy": torch.ones_like(old)},
        )
        metrics["actor/entropy"] = 1.0
        metrics["perf/mfu/actor_infer"] = 0.25
        return batch

    trainer_cls._compute_old_log_prob = compute
    tracking_cls.log = lambda self, data, step, backend=None: logged.__setitem__(step, data)
    assert install_old_logprob_cadence() == 10
    assert install_old_logprob_cadence() == 10

    class _ConcreteTrainer(trainer_cls):
        def on_sample_end(self):
            pass

        def on_step_end(self):
            pass

    trainer, tracker = object.__new__(_ConcreteTrainer), object.__new__(tracking_cls)
    rollout = torch.randn(4, 6)
    for step in range(1, 22):
        trainer.global_steps = step
        batch = _seed_batch(fake_tq, rollout)
        metrics = {}
        batch = trainer._compute_old_log_prob(batch, metrics)
        saved = fake_tq.store[(tuple(batch.keys), batch.partition_id)]
        assert torch.equal(saved["old_log_probs"], rollout)
        tracker.log(
            {
                "actor/entropy": 1.0,
                "training/rollout_probs_diff_max": 0.0,
                "rollout_corr/kl": 0.0,
                "perf/mfu/actor_infer": 0.25,
                "critic/score/mean": 2.0,
            },
            step,
        )
    assert calls == [1, 10, 20]
    assert logged[3] == {"critic/score/mean": 2.0, "actor/old_log_prob_recomputed": 0}
    assert logged[10]["actor/entropy"] == 1.0
    assert logged[10]["actor/old_log_prob_recomputed"] == 1
    assert logged[10]["actor/old_vs_rollout_bitwise_mismatched_tokens"] == 0
    assert logged[10]["actor/old_vs_rollout_valid_tokens"] == 20


def test_recompute_step_stops_on_one_ulp_mismatch(trainer_api):
    from invariant_kernel.integrations.verl.old_logprob_cadence import install_old_logprob_cadence

    trainer_cls, _, fake_tq = trainer_api

    def compute(self, batch, metrics):
        del metrics
        data = fake_tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"]
        )
        old = data["rollout_log_probs"].clone()
        old[0, 0] = torch.nextafter(old[0, 0], torch.tensor(0.0))
        fake_tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields={"old_log_probs": old}
        )
        return batch

    trainer_cls._compute_old_log_prob = compute
    install_old_logprob_cadence(10)

    class _ConcreteTrainer(trainer_cls):
        def on_sample_end(self):
            pass

        def on_step_end(self):
            pass

    trainer = object.__new__(_ConcreteTrainer)
    trainer.global_steps = 10
    batch = _seed_batch(fake_tq, torch.randn(4, 6) - 1)
    with pytest.raises(RuntimeError, match="differ bitwise"):
        trainer._compute_old_log_prob(batch, {})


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
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker

    setup_worker()
    from invariant_kernel.integrations.verl.qwen3_8.old_logprob import install_optional_old_entropy
    from invariant_kernel.integrations.verl.old_logprob_cadence import install_old_logprob_cadence

    trainer_cls, _, fake_tq = trainer_api
    install_optional_old_entropy()

    seq_rows = [torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6, 7, 8, 9, 10])]
    resp_mask = torch.nested.nested_tensor(
        [torch.tensor([1, 1], dtype=torch.long), torch.tensor([1, 1, 1], dtype=torch.long)],
        layout=torch.jagged,
    )

    class Worker:
        def compute_log_prob(self, batch):
            assert batch.extra_info["calculate_entropy"] is False
            lp_nested = torch.nested.nested_tensor(
                [r.float() / -10.0 for r in seq_rows], layout=torch.jagged
            )
            fake_tq.kv_batch_put(
                keys=batch.keys, partition_id=batch.partition_id, fields={"log_probs": lp_nested}
            )
            return batch

    cfg = OmegaConf.create(
        {
            "algorithm": {},
            "actor_rollout_ref": {
                "actor": {"loss_agg_mode": "token-mean", "loss_scale_factor": None},
                "rollout": {"temperature": 1.0, "calculate_log_probs": False},
            },
            "qwen38_old_log_prob_calculate_entropy": False,
        }
    )
    trainer = SimpleNamespace(config=cfg, actor_rollout_wg=Worker(), global_steps=1)
    keys = ("r0", "r1")
    fake_tq.store[(keys, "train")] = {"response_mask": resp_mask}
    batch = _FakeKVBatchMeta(keys, "train")
    trainer_cls._compute_old_log_prob(trainer, batch, {})
    rollout = fake_tq.store[(keys, "train")]["old_log_probs"]

    install_old_logprob_cadence(10)
    fake_tq.store[(keys, "train")] = {"response_mask": resp_mask, "rollout_log_probs": rollout}
    metrics1 = {}
    trainer_cls._compute_old_log_prob(trainer, _FakeKVBatchMeta(keys, "train"), metrics1)
    assert "entropy" not in fake_tq.store[(keys, "train")]
    assert "actor/entropy" not in metrics1
    assert metrics1["actor/old_log_prob_recomputed"] == 1
    first_lp = fake_tq.store[(keys, "train")]["old_log_probs"].values().clone()

    trainer.global_steps = 2
    fake_tq.store[(keys, "train")] = {"response_mask": resp_mask, "rollout_log_probs": rollout}
    metrics2 = {"actor/entropy": 9.9}
    trainer_cls._compute_old_log_prob(trainer, _FakeKVBatchMeta(keys, "train"), metrics2)
    assert "actor/entropy" not in metrics2
    assert metrics2["actor/old_log_prob_recomputed"] == 0
    assert torch.equal(fake_tq.store[(keys, "train")]["old_log_probs"].values(), first_lp)


def test_gemma4_task_runner_installs_cadence_after_model_patches(trainer_api, monkeypatch):
    from invariant_kernel.integrations.verl.gemma4 import task_runner
    from invariant_kernel.integrations.verl.gemma4.patches import orchestrator

    trainer_cls, _, _ = trainer_api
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


def test_cadence_integrates_with_gate1_tracker_reused_vs_independent_counts(
    trainer_api, monkeypatch, tmp_path
):
    from verl.utils.debug import metrics as debug_metrics
    from invariant_kernel.integrations.verl.gate1 import (
        get_rl_gate1_trajectory_state,
        install_rl_gate1_capture,
        write_rl_terminal_receipt,
    )
    from invariant_kernel.integrations.verl.old_logprob_cadence import (
        install_old_logprob_cadence,
        reset_old_logprob_cadence_state,
    )

    trainer_cls, _, fake_tq = trainer_api
    monkeypatch.setattr(debug_metrics, "calculate_debug_metrics", lambda data: {"upstream": 1})

    def compute(self, batch, metrics):
        del metrics
        data = fake_tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"]
        )
        fake_tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields={"old_log_probs": data["rollout_log_probs"].clone()},
        )
        return batch

    trainer_cls._compute_old_log_prob = compute
    install_old_logprob_cadence(10)
    art = tmp_path / "gemma4_gate1.json"
    term = tmp_path / "rl_terminal_receipt.json"
    install_rl_gate1_capture("gemma4", artifact_path=art, run_id="run-cadence-int", target_steps=20)

    class _ConcreteTrainer(trainer_cls):
        def on_sample_end(self):
            pass

        def on_step_end(self):
            pass

    trainer = object.__new__(_ConcreteTrainer)
    rollout = torch.randn(4, 6)
    responses = torch.randint(1, 50, (4, 6), dtype=torch.long)
    try:
        for step in range(1, 21):
            trainer.global_steps = step
            batch = _seed_batch(fake_tq, rollout)
            trainer._compute_old_log_prob(batch, {})
            saved = fake_tq.store[(tuple(batch.keys), batch.partition_id)]
            debug_metrics.calculate_debug_metrics(
                SimpleNamespace(
                    batch={
                        "rollout_log_probs": saved["rollout_log_probs"],
                        "old_log_probs": saved["old_log_probs"],
                        "response_mask": saved["response_mask"],
                        "responses": responses,
                    },
                    meta_info={"global_steps": step},
                )
            )
        state = get_rl_gate1_trajectory_state()
        assert state is not None
        assert state["evaluated_steps"] == 20
        assert state["independent_evaluated_steps"] == 3
        assert state["cadence_reused_steps"] == 17
        rec = write_rl_terminal_receipt(
            term,
            "gemma4",
            terminal_status="completed",
            completed_steps=20,
            exit_code=0,
            degradations=[],
            allocator_oom_retries=0,
        )
        assert rec["independent_evaluated_steps"] == 3
        assert rec["cadence_reused_steps"] == 17
    finally:
        reset_old_logprob_cadence_state()
