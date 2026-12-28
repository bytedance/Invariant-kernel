# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Behavioral CPU tests of Q38 RL seams; no GPU lifecycle claim."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from _shared.refs import tiny_qwen38_ple_model as tiny_model
from invariant_kernel.integrations.verl.qwen3_8.fsdp import (
    NG, freeze_parameters, install_cpu_table_lifecycle, published_parameters,
    validate_engine,
)


def test_early_ray_hook_never_imports_frameworks():
    code = """
import sys
from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker
setup_worker(); setup_worker()
assert not {'torch','vllm','verl','transformers','ray'}.intersection(sys.modules)
"""
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    existing_pp = os.environ.get("PYTHONPATH")
    env = {
        **os.environ,
        "PYTHONPATH": f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir,
    }
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_cpu_ngram_survives_apply_and_state_reload():
    model = tiny_model()
    freeze_parameters(model)
    table = model.get_parameter(NG)
    install_cpu_table_lifecycle(model)
    install_cpu_table_lifecycle(model)
    original = table.clone()
    model.to(dtype=torch.float32)
    assert model.get_parameter(NG) is table and table.dtype == torch.bfloat16
    state = model.state_dict()
    assert NG not in state
    model.load_state_dict(state, strict=True)
    assert torch.equal(table, original)
    assert all(not p.requires_grad for n, p in model.named_parameters() if '.ple.' in n or 'visual' in n)


def test_publication_consumes_updated_trainable_parameters_only():
    model = tiny_model()
    freeze_parameters(model)
    before = dict(published_parameters(model, "cpu"))["lm_head.weight"].clone()
    with torch.no_grad():
        model.lm_head.weight.add_(1)
    after = dict(published_parameters(model, "cpu"))
    assert set(after) == {'lm_head.weight'}
    assert not torch.equal(before, after['lm_head.weight'])
    assert not after['lm_head.weight'].requires_grad
    freeze_parameters(model, reference=True)
    with pytest.raises(RuntimeError, match="trainable"):
        list(published_parameters(model, "cpu"))


@pytest.mark.parametrize('use_remove_padding', [False, True])
def test_supported_engine_frontends_admit_dense_and_packed(use_remove_padding, monkeypatch):
    if importlib.util.find_spec('verl') is None:
        from invariant_kernel.integrations.verl.qwen3_8 import precision

        def _cpu_resolve_storage_dtype(config):
            configured = getattr(config, 'model_dtype', None) or 'fp32'
            if configured not in ('fp32', 'bf16'):
                raise RuntimeError('Q38 parameter storage requires FP32 or historical BF16')
            return torch.bfloat16

        monkeypatch.setattr(precision, 'resolve_storage_dtype', _cpu_resolve_storage_dtype)
    engine = SimpleNamespace(engine_config=SimpleNamespace(strategy='fsdp2', model_dtype='bf16'),
                             model_config=SimpleNamespace(use_fused_kernels=False, use_liger=False),
                             use_remove_padding=use_remove_padding, ulysses_sequence_parallel_size=1)
    validate_engine(engine)


@pytest.mark.parametrize('field,value', [('use_remove_padding', None), ('ulysses_sequence_parallel_size', 2)])
def test_unsupported_engine_frontends_fail_before_loading(field, value):
    engine = SimpleNamespace(engine_config=SimpleNamespace(strategy='fsdp2', model_dtype='bf16'),
                             model_config=SimpleNamespace(use_fused_kernels=False, use_liger=False),
                             use_remove_padding=False, ulysses_sequence_parallel_size=1)
    setattr(engine, field, value)
    with pytest.raises(RuntimeError):
        validate_engine(engine)


def test_actual_verl_output_callback_and_entropy_backward(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip('verl')
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker
    setup_worker()
    from verl.utils import torch_functional as verl_functional
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from invariant_kernel.integrations.verl.qwen3_8.output_policy import install_qwen38_output_policy
    from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import install_qwen38_invariant_logprobs
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_inputs', FSDPEngineWithLMHead.prepare_model_inputs)
    monkeypatch.setattr(FSDPEngineWithLMHead, 'prepare_model_outputs', FSDPEngineWithLMHead.prepare_model_outputs)
    monkeypatch.setattr(verl_functional, 'entropy_from_logits', verl_functional.entropy_from_logits)
    install_qwen38_invariant_logprobs(strict=True)
    install_qwen38_output_policy()
    install_qwen38_output_policy()
    cfg = SimpleNamespace(hf_config=SimpleNamespace(model_type='qwen4_exp'), tokenizer=range(248077),
                          processor=SimpleNamespace(image_token_id=248056, video_token_id=248057))
    engine = SimpleNamespace(model_config=cfg, engine_config=SimpleNamespace(batch_invariant=False, entropy_checkpointing=False))
    x = torch.randn(1, 3, 248320, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([10, 11, 12])
    micro = {'input_ids': torch.nested.nested_tensor([labels], layout=torch.jagged),
             'use_remove_padding': False, 'calculate_entropy': True}
    args = {'input_ids_rmpad_rolled': labels, 'temperature': torch.ones(1)}
    out = FSDPEngineWithLMHead.prepare_model_outputs(engine, SimpleNamespace(logits=x), args, micro, None)
    assert torch.isfinite(x).all()
    assert all(torch.isfinite(v.values()).all() for v in out.values())
    (-out['log_probs'].values().mean()-.01*out['entropy'].values().mean()).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[..., 248077:]) == 0
    assert torch.count_nonzero(x.grad[..., [248056,248057]]) == 0


def test_contract_rejects_changed_receipt(tmp_path):
    from invariant_kernel.runtime_validation import sha256
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import read_bound_json
    p = tmp_path / 'receipt.json'
    p.write_text('{"ok":true}')
    digest = sha256(p)
    assert read_bound_json(p, digest)['ok']
    p.write_text('{"ok":false}')
    with pytest.raises(RuntimeError, match='digest'):
        read_bound_json(p, digest)


@pytest.mark.parametrize('bad', [{'NCCL_IB_DISABLE':'1'}, {'NCCL_NET':'Socket'},
                               {'VLLM_BATCH_INVARIANT':'0'},
                               {'VLLM_CUSTOM_ALLREDUCE_ALGO':'default'}])
def test_worker_environment_rejects_silent_route_or_network_downgrades(bad):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import REQUIRED_ENV, validate_environment
    assert 'VLLM_CUSTOM_ALLREDUCE_ALGO' not in REQUIRED_ENV
    env = dict(REQUIRED_ENV)
    validate_environment(env)
    env.update(bad)
    with pytest.raises(RuntimeError, match='environment preflight'):
        validate_environment(env)


def _qwen38_rl_contract_config(max_model_len: int, *, tp: int = 4, ep: int | None = None) -> dict:
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import (
        EXTERNAL_LIB,
        WORKER_EXTENSION,
        WORKER_HOOK,
    )
    resolved_ep = tp if ep is None else ep

    return {
        "trainer": {"nnodes": 1, "n_gpus_per_node": 8},
        "data": {
            "train_batch_size": 8,
            "max_prompt_length": max(1, max_model_len // 2) if max_model_len > 1 else 1,
            "max_response_length": max(1, max_model_len - max(1, max_model_len // 2)) if max_model_len > 1 else 1,
        },
        "algorithm": {"rollout_correction": {"bypass_mode": False}},
        "ray_kwargs": {
            "ray_init": {"runtime_env": {"worker_process_setup_hook": WORKER_HOOK, "env_vars": {}}}
        },
        "actor_rollout_ref": {
            "model": {
                "external_lib": EXTERNAL_LIB,
                "use_remove_padding": True,
                "use_fused_kernels": False,
                "use_liger": False,
            },
            "actor": {
                "strategy": "fsdp2",
                "ppo_mini_batch_size": 8,
                "ppo_micro_batch_size_per_gpu": 1,
                "fsdp_config": {"fsdp_size": 8, "model_dtype": "fp32", "ulysses_sequence_parallel_size": 1},
            },
            "ref": {
                "strategy": "fsdp2",
                "log_prob_micro_batch_size_per_gpu": 1,
                "fsdp_config": {"fsdp_size": 8, "model_dtype": "fp32", "ulysses_sequence_parallel_size": 1},
            },
            "rollout": {
                "n": 1,
                "temperature": 1.0,
                "top_k": -1,
                "top_p": 1.0,
                "val_kwargs": {"temperature": 0.6, "top_k": -1, "top_p": 0.95, "do_sample": True},
                "tensor_model_parallel_size": tp,
                "expert_parallel_size": resolved_ep,
                "data_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "enable_prefix_caching": True,
                "enable_chunked_prefill": False,
                "enable_sleep_mode": True,
                "free_cache_engine": True,
                "calculate_log_probs": True,
                "log_prob_micro_batch_size_per_gpu": 1,
                "max_model_len": max_model_len,
                "max_num_batched_tokens": max(1, max_model_len),
                "engine_kwargs": {
                    "vllm": {
                        "worker_extension_cls": WORKER_EXTENSION,
                        "kernel_config": {"moe_backend": "triton"},
                        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                        "scheduler_cls": "invariant_kernel.integrations.vllm.qwen3_8.scheduler.WholePrefillAsyncScheduler",
                    }
                },
            },
        },
    }


@pytest.mark.parametrize("max_model_len", [4096, 12288, 16384, 32768, 65536, 131072, 262144])
def test_rl_contract_accepts_positive_model_len_up_to_262k(max_model_len: int):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import validate_config

    result = validate_config(_qwen38_rl_contract_config(max_model_len))
    assert result["training_world_size"] == 8
    assert result["TP"] == 4 and result["EP"] == 4


@pytest.mark.parametrize("bad_model_len", [0, -1, -4096])
def test_rl_contract_rejects_non_positive_model_len(bad_model_len: int):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import validate_config

    with pytest.raises(RuntimeError, match="max_model_len"):
        validate_config(_qwen38_rl_contract_config(bad_model_len))


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_rl_contract_accepts_general_tp_ep_topologies(tp_size: int):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import validate_config

    result = validate_config(_qwen38_rl_contract_config(4096, tp=tp_size, ep=tp_size))
    assert result["training_world_size"] == 8
    assert result["TP"] == tp_size
    assert result["EP"] == tp_size
    assert result["rollout_replicas"] == 8 // tp_size


@pytest.mark.parametrize(("tp_size", "ep_size"), [(3, 3), (4, 2), (2, 4)])
def test_rl_contract_rejects_invalid_tp_ep_topologies(tp_size: int, ep_size: int):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import validate_config

    with pytest.raises(RuntimeError, match="parallel_size"):
        validate_config(_qwen38_rl_contract_config(4096, tp=tp_size, ep=ep_size))


def test_verify_worker_contract_accepts_symm_p2p_and_rejects_legacy_nvshmem(tmp_path, monkeypatch):
    import json
    from invariant_kernel.runtime_validation import sha256
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import qsa_training_config
    from invariant_kernel.integrations.verl.qwen3_8 import rl_contract

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    runtime_manifest = tmp_path / "runtime.json"
    runtime_manifest.write_text('{"ok":true}')
    ckpt_receipt = tmp_path / "ckpt.json"
    ckpt_receipt.write_text(json.dumps({
        "ok": True,
        "kind": "qwen38_exact_checkpoint_preflight",
        "model": {
            "identity": rl_contract.MODEL_ID,
            "revision": rl_contract.MODEL_REVISION,
            "snapshot_bytes": 360023351514,
            "weight_shards": 131,
            "local_root": str(model_dir),
        },
    }))
    contract_payload = {
        "qsa_training": qsa_training_config(),
        "runtime": {"path": str(runtime_manifest), "sha256": sha256(runtime_manifest)},
        "checkpoint": {"path": str(ckpt_receipt), "sha256": sha256(ckpt_receipt)},
    }
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps(contract_payload))

    for key, value in rl_contract.REQUIRED_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
    monkeypatch.setattr("invariant_kernel.runtime_validation.verify_runtime", lambda p, **kw: None)

    assert (
        rl_contract.verify_worker_contract(
            model_dir,
            contract_path=contract_path,
            contract_sha256=sha256(contract_path),
            runtime_manifest=runtime_manifest,
            report_dir=tmp_path,
        )
        == sha256(ckpt_receipt)
    )

    legacy_path = tmp_path / "legacy_contract.json"
    legacy_path.write_text(json.dumps({**contract_payload, "nvshmem": {"path": "x", "sha256": "0" * 64}}))
    with pytest.raises(RuntimeError, match="retired"):
        rl_contract.verify_worker_contract(
            model_dir,
            contract_path=legacy_path,
            contract_sha256=sha256(legacy_path),
        )


def test_qwen38_dapo_8gpu_recipe_validation_and_models_qwen38_preserved():
    """Single-node 8-GPU Qwen3.8 recipe validates cleanly while leaving 32-GPU models/qwen38.yaml intact."""
    import importlib.util
    from pathlib import Path
    import yaml

    from entry.rl.main import compose_recipe
    from entry.rl.validate import validate_arm_isolation, validate_rl_config

    has_verl_schema = all(
        importlib.util.find_spec(m) is not None for m in ("verl", "omegaconf", "hydra")
    )

    repo_root = Path(__file__).resolve().parents[2]
    models_qwen38 = yaml.safe_load(
        (repo_root / "configs/rl/models/qwen38.yaml").read_text(encoding="utf-8")
    )
    assert models_qwen38["trainer"]["nnodes"] == 4
    assert models_qwen38["_arm_overrides"]["invariant_veomni"]["actor_rollout_ref"]["actor"]["veomni"]["fsdp_size"] == 32

    inv = compose_recipe("qwen38_dapo_8gpu", arm="invariant_veomni")
    nat = compose_recipe("qwen38_dapo_8gpu", arm="native_veomni")
    rep_inv = validate_rl_config(
        inv.config, arm="invariant_veomni", check_paths=False, check_verl_schema=has_verl_schema
    )
    assert rep_inv["ok"], f"invariant_veomni validation failed: {rep_inv['errors']}"
    rep_nat = validate_rl_config(
        nat.config, arm="native_veomni", check_paths=False, check_verl_schema=has_verl_schema
    )
    assert rep_nat["ok"], f"native_veomni validation failed: {rep_nat['errors']}"
    iso = validate_arm_isolation(inv.config, nat.config, arm_a="invariant_veomni", arm_b="native_veomni")
    assert iso["ok"], f"arm isolation failed: {iso['violations']}"

    cfg = inv.config
    assert cfg["trainer"]["nnodes"] == 1
    assert cfg["trainer"]["n_gpus_per_node"] == 8
    actor = cfg["actor_rollout_ref"]["actor"]
    assert actor["ppo_max_token_len_per_gpu"] == 12288
    veomni = actor["veomni"]
    assert veomni["fsdp_size"] == 8
    assert veomni["expert_parallel_size"] == 8
    assert veomni["param_offload"] is True
    assert veomni["optimizer_offload"] is True
    assert veomni["enable_async_activation_offload"] is False
    assert veomni["activation_offload_modules"] == ["model.language_model.layers.{*}"]
    assert veomni["activation_offload_host_cache_limit_gb"] == pytest.approx(8.0)
    assert cfg["actor_rollout_ref"]["ref"]["veomni"]["expert_parallel_size"] == 8
    opt_override = actor["optim"]["override_optimizer_config"]
    assert opt_override["state_offload"] == "cpu"
    assert opt_override["state_offload_device_memory_fraction"] == pytest.approx(0.4)
    assert opt_override["state_offload_pin_memory"] is True
    rollout = cfg["actor_rollout_ref"]["rollout"]
    assert rollout["tensor_model_parallel_size"] == 4
    assert rollout["expert_parallel_size"] == 4
    assert rollout["load_format"] == "auto"
    comp = rollout["engine_kwargs"]["vllm"]["compilation_config"]
    assert comp["mode"] == 3
    assert comp["cudagraph_mode"] == "FULL_AND_PIECEWISE"


def test_qwen38_worker_preprocess_injects_invariant_compilation_config(monkeypatch):
    """vLLMHttpServer._preprocess_engine_kwargs injects Qwen3.8 mode=3 splitting_ops only on invariant qwen4_exp."""
    from types import ModuleType, SimpleNamespace
    from invariant_kernel.integrations.verl.qwen3_8 import worker as q38_worker

    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.build_cli_args_from_config = lambda cfg: []

    class _FakeHttpServer:
        def __init__(self, model_type: str):
            self.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))

        def _preprocess_engine_kwargs(self, engine_kwargs):
            engine_kwargs.setdefault("touched_by_orig", True)

        async def _sleep_hybrid(self):
            return "orig"

    fake_mod.vLLMHttpServer = _FakeHttpServer
    q38_worker._patch(fake_mod)

    # Invariant qwen4_exp: enriches compilation_config with mode=3 + FULL_AND_PIECEWISE + splitting_ops.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    srv_q38 = _FakeHttpServer("qwen4_exp")
    kwargs_inv = {"compilation_config": {"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}}
    srv_q38._preprocess_engine_kwargs(kwargs_inv)
    assert kwargs_inv["touched_by_orig"] is True
    assert kwargs_inv["compilation_config"]["mode"] == 3
    assert kwargs_inv["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert len(kwargs_inv["compilation_config"]["splitting_ops"]) > 0

    # Non-invariant qwen4_exp: leaves compilation_config untouched.
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    kwargs_nat = {"compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE"}}
    srv_q38._preprocess_engine_kwargs(kwargs_nat)
    assert "splitting_ops" not in kwargs_nat["compilation_config"]

    # Other model_type: leaves compilation_config untouched even when VLLM_BATCH_INVARIANT=1.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    srv_other = _FakeHttpServer("qwen3_5")
    kwargs_other = {"compilation_config": {"mode": 3}}
    srv_other._preprocess_engine_kwargs(kwargs_other)
    assert "splitting_ops" not in kwargs_other["compilation_config"]
