# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU checks of the actual pinned VeRL old-logprob/metric boundary."""
import inspect
from types import SimpleNamespace

import pytest
import torch


def test_old_entropy_off_preserves_scores_and_actor_update():
    pytest.importorskip('verl')
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker
    setup_worker()
    from invariant_kernel.integrations.verl.qwen3_8.old_logprob import install_optional_old_entropy
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils import tensordict_utils as tu
    from omegaconf import OmegaConf

    actor_update = RayPPOTrainer._update_actor
    install_optional_old_entropy()
    install_optional_old_entropy()
    assert RayPPOTrainer._update_actor is actor_update
    flags = []

    class Worker:
        def compute_log_prob(self, data):
            enabled = tu.get_non_tensor_data(data, 'calculate_entropy', None)
            flags.append(enabled)
            ids = data['input_ids']
            values = ids.values().float() / -10
            output = {'log_probs': torch.nested.nested_tensor_from_jagged(values, ids.offsets())}
            if enabled:
                output['entropy'] = torch.nested.nested_tensor_from_jagged(values.abs(), ids.offsets())
            result = tu.get_tensordict(output)
            tu.assign_non_tensor_data(result, 'metrics', {'mfu': 0.25})
            return result

    def run(enabled):
        cfg = OmegaConf.create({'actor_rollout_ref': {'actor': {}},
                                'qwen38_old_log_prob_calculate_entropy': enabled})
        trainer = SimpleNamespace(config=cfg, actor_rollout_wg=Worker())
        ids = torch.tensor([[0, 1, 2, 3, 4, 0], [5, 6, 7, 8, 9, 10],
                            [0, 11, 12, 13, 0, 0], [14, 15, 16, 17, 18, 0]])
        mask = ids.ne(0).long()
        batch = DataProto.from_dict({'input_ids': ids, 'prompts': ids[:, :3],
                                     'responses': ids[:, 3:], 'attention_mask': mask,
                                     'response_mask': mask[:, 3:],
                                     'position_ids': (mask.cumsum(-1)-1).clamp_min(0)})
        result, mfu = RayPPOTrainer._compute_old_log_prob(trainer, batch)
        assert mfu == 0.25
        assert ('entropys' in result.batch) is enabled
        return result

    enabled, disabled = run(True), run(False)
    assert flags == [True, False]
    assert torch.equal(enabled.batch['old_log_probs'], disabled.batch['old_log_probs'])

    # Execute the real patched fit consumer block with both returned payloads.
    source = inspect.getsource(RayPPOTrainer.fit)
    start = source.index('metrics["perf/mfu/actor_infer"] = old_log_prob_mfu')
    end = source.index('if "routed_experts" in batch.batch', start)
    import textwrap
    block = textwrap.dedent(' '*24 + source[start:end])
    for result, expected_entropy in [(enabled, True), (disabled, False)]:
        metrics = {}
        namespace = dict(metrics=metrics, old_log_prob=result, old_log_prob_mfu=.25,
                         batch=SimpleNamespace(batch={'response_mask': torch.ones(4, 3)}),
                         self=SimpleNamespace(config=OmegaConf.create({'actor_rollout_ref': {'actor': {
                             'loss_agg_mode': 'token-mean', 'loss_scale_factor': None}}})),
                         agg_loss=lambda **kwargs: kwargs['loss_mat'].mean())
        exec(block, namespace)
        assert ('actor/entropy' in metrics) is expected_entropy
        assert metrics['perf/mfu/actor_infer'] == .25
        assert 'entropys' not in result.batch
