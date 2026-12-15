# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU-only launch contract for local Q38 invariant RL preflight."""
import json
import os
from pathlib import Path

from invariant_kernel.runtime_validation import sha256

MODEL_ID = "Qwen/Qwen3.8-Flash-Next"
MODEL_REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
EXTERNAL_LIB = "invariant_kernel.integrations.verl.qwen3_8.rl"
WORKER_HOOK = "invariant_kernel.integrations.verl.qwen3_8.worker.setup_worker"
WORKER_EXTENSION = "invariant_kernel.integrations.verl.qwen3_8.worker.Qwen38WorkerExtension"
REQUIRED_ENV = {
    "VLLM_PLUGINS": "invariant_kernel_qwen38,invariant_kernel_qwen38_gdn,invariant_kernel_qwen38_qsa,invariant_kernel_qwen38_moe",
    "VLLM_BATCH_INVARIANT": "1",
}
_SUPPORTED_TP_SIZES = (1, 2, 4, 8)
_SUPPORTED_CUSTOM_AR_ALGOS = (None, "", "symm_p2p", "1stage")

QSA_DEFAULT_ENV: dict[str, str] = {}


def read_bound_json(path, expected_sha256):
    if len(expected_sha256) != 64 or sha256(path) != expected_sha256:
        raise RuntimeError(f"preflight receipt digest mismatch: {path}")
    return json.loads(Path(path).read_text())


def verify_checkpoint_receipt(path, expected_sha256, model_path):
    report = read_bound_json(path, expected_sha256)
    model = report.get("model", {})
    if (not report.get("ok") or report.get("kind") != "qwen38_exact_checkpoint_preflight"
            or model.get("identity") != MODEL_ID or model.get("revision") != MODEL_REVISION
            or model.get("snapshot_bytes") != 360023351514 or model.get("weight_shards") != 131
            or Path(model.get("local_root", "")).resolve() != Path(model_path).resolve()):
        raise RuntimeError("Q38 requires its exact full multimodal checkpoint verifier receipt")
    return expected_sha256


def validate_config(config):
    """Validate resolved nested config, including topology and non-bypass scoring."""
    def get(key):
        value = config
        for part in key.split("."):
            value = value.get(part, {}) if hasattr(value, "get") else {}
        return value

    required = {
        "actor_rollout_ref.model.external_lib": EXTERNAL_LIB,
        "actor_rollout_ref.model.use_fused_kernels": False,
        "actor_rollout_ref.model.use_liger": False,
        "actor_rollout_ref.rollout.data_parallel_size": 1,
        "actor_rollout_ref.rollout.pipeline_model_parallel_size": 1,
        "actor_rollout_ref.rollout.enable_prefix_caching": True,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.rollout.enable_sleep_mode": True,
        "actor_rollout_ref.rollout.free_cache_engine": True,
        "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls": WORKER_EXTENSION,
        "actor_rollout_ref.rollout.engine_kwargs.vllm.kernel_config.moe_backend": "triton",
        "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode": 0,
        "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode": "FULL_DECODE_ONLY",
        "actor_rollout_ref.rollout.engine_kwargs.vllm.scheduler_cls":
            "invariant_kernel.integrations.vllm.qwen3_8.scheduler.WholePrefillAsyncScheduler",
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.ref.strategy": "fsdp2",
        "algorithm.rollout_correction.bypass_mode": False,
        "ray_kwargs.ray_init.runtime_env.worker_process_setup_hook": WORKER_HOOK,
    }
    for role in ("actor", "ref"):
        required[f"actor_rollout_ref.{role}.fsdp_config.model_dtype"] = "fp32"
        required[f"actor_rollout_ref.{role}.fsdp_config.ulysses_sequence_parallel_size"] = 1
    errors = [f"{k}: expected {v!r}, got {get(k)!r}" for k, v in required.items() if get(k) != v]
    tp = get("actor_rollout_ref.rollout.tensor_model_parallel_size")
    ep = get("actor_rollout_ref.rollout.expert_parallel_size")
    if type(tp) is not int or tp not in _SUPPORTED_TP_SIZES:
        errors.append(
            "actor_rollout_ref.rollout.tensor_model_parallel_size: "
            f"expected one of {_SUPPORTED_TP_SIZES}, got {tp!r}"
        )
    if type(ep) is not int or ep not in _SUPPORTED_TP_SIZES or (type(tp) is int and tp in _SUPPORTED_TP_SIZES and ep != tp):
        errors.append(
            "actor_rollout_ref.rollout.expert_parallel_size: "
            f"expected {tp!r} in {_SUPPORTED_TP_SIZES}, got {ep!r}"
        )
    use_remove_padding = get("actor_rollout_ref.model.use_remove_padding")
    if type(use_remove_padding) is not bool:
        errors.append(
            "actor_rollout_ref.model.use_remove_padding: expected False or True, "
            f"got {use_remove_padding!r}"
        )
    from ..rollout_sampling import check_rollout_sampling
    try:
        check_rollout_sampling(get("actor_rollout_ref.rollout"), "Q38")
    except RuntimeError as exc:
        errors.append(str(exc))
    for key in ("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
                "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu"):
        value = get(key)
        if type(value) is not int or value not in (1, 2, 4, 6):
            errors.append(f"{key}: expected microbatch 1, 2, 4 or 6, got {value!r}")
    numeric = ("data.train_batch_size", "actor_rollout_ref.rollout.n", "data.max_prompt_length",
               "data.max_response_length", "actor_rollout_ref.rollout.max_num_batched_tokens",
               "actor_rollout_ref.rollout.max_model_len")
    for key in numeric:
        if not isinstance(get(key), int) or isinstance(get(key), bool) or get(key) <= 0:
            errors.append(f"{key} must be a positive integer")
    if errors:
        raise RuntimeError("Q38 RL config preflight failed:\n" + "\n".join(errors))
    nodes, per_node = get("trainer.nnodes"), get("trainer.n_gpus_per_node")
    if (
        type(nodes) is not int
        or nodes < 1
        or type(per_node) is not int
        or per_node not in _SUPPORTED_TP_SIZES
        or (nodes > 1 and per_node != 8)
        or per_node % tp != 0
    ):
        errors.append(
            f"Q38 RL replica placement requires positive nnodes, valid GPUs/node divisible by TP={tp}"
        )
    else:
        world = nodes * per_node
        if world % tp != 0:
            errors.append(f"training world {world} must be divisible by TP={tp}")
        for role in ("actor", "ref"):
            if get(f"actor_rollout_ref.{role}.fsdp_config.fsdp_size") != world:
                errors.append(f"{role} FSDP size must equal training world {world}")
        if get("data.train_batch_size") * get("actor_rollout_ref.rollout.n") % world:
            errors.append("rollout sequences must divide across training ranks")
        mini = get("actor_rollout_ref.actor.ppo_mini_batch_size")
        micro = get("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu")
        if type(mini) is not int or mini <= 0:
            errors.append("PPO minibatch must be a positive integer")
        elif mini * get("actor_rollout_ref.rollout.n") % (world * micro):
            errors.append("PPO minibatch sequences must divide across ranks and actor microbatches")
    model_len = get("actor_rollout_ref.rollout.max_model_len")
    if model_len <= 0:
        errors.append("Q38 RL requires positive max_model_len")
    sequence_len = get("data.max_prompt_length") + get("data.max_response_length")
    if sequence_len > model_len:
        errors.append("prompt+response exceeds max_model_len")
    engine_len = get("actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len")
    if engine_len != {} and engine_len != model_len:
        errors.append("vLLM engine max_model_len differs from rollout max_model_len")
    capacity = moe_token_capacity(get("ray_kwargs.ray_init.runtime_env.env_vars"))
    max_micro = max(get(key) for key in (
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu"))
    if sequence_len * max_micro > capacity:
        errors.append("dense training rows exceed configured Q38 MoE token capacity")
    if get("actor_rollout_ref.rollout.max_num_batched_tokens") < model_len:
        errors.append("whole prefill needs a batch-token budget at least max_model_len")
    if errors:
        raise RuntimeError("Q38 RL config preflight failed:\n" + "\n".join(errors))
    return dict(training_world_size=world, rollout_replicas=world // tp,
                TP=tp, EP=ep, vllm_DP=1, replica_nnodes=1)


def moe_token_capacity(env=None, *, capacity: int | None = None):
    del env
    from invariant_kernel.kernels.qwen38.moe import QWEN38_MOE_STRUCTURAL_MAX_TOKENS

    value = QWEN38_MOE_STRUCTURAL_MAX_TOKENS if capacity is None else int(capacity)
    if not 1 <= value <= QWEN38_MOE_STRUCTURAL_MAX_TOKENS:
        raise ValueError(f"Q38 MoE token capacity must be in [1, {QWEN38_MOE_STRUCTURAL_MAX_TOKENS}]")
    return value


def validate_environment(env):
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import qsa_training_config
    qsa_training_config()
    errors = [f"{k}={v}" for k, v in REQUIRED_ENV.items() if env.get(k) != v]
    algo = env.get("VLLM_CUSTOM_ALLREDUCE_ALGO")
    if algo not in _SUPPORTED_CUSTOM_AR_ALGOS:
        errors.append(f"unsupported VLLM_CUSTOM_ALLREDUCE_ALGO={algo!r}")
    if env.get("NCCL_IB_DISABLE") == "1" or env.get("NCCL_NET", "").lower() == "socket":
        errors.append("single-host model-gate NCCL network restrictions cannot define multi-node RL")
    if errors:
        raise RuntimeError("Q38 RL environment preflight failed: " + "; ".join(errors))


def verify_worker_contract(
    model_path,
    contract_path: str | os.PathLike[str] | None = None,
    contract_sha256: str | None = None,
    *,
    runtime_manifest: str | os.PathLike[str] | None = None,
    report_dir: str | os.PathLike[str] | None = None,
):
    from invariant_kernel.runtime_validation import verify_runtime

    validate_environment(os.environ)
    if not contract_path or not contract_sha256:
        raise RuntimeError("Q38 RL worker verification requires explicit contract_path and contract_sha256")
    contract = read_bound_json(contract_path, contract_sha256)
    for key, value in contract.get("training_environment", {}).items():
        if os.environ.get(key) != value:
            raise RuntimeError(f"Q38 worker training environment differs: {key}")
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import qsa_training_config
    # Old contracts describe the replay provider. New launch contracts bind
    # the selected backward/checkpoint policy on every Ray worker.
    expected_qsa = contract.get("qsa_training", qsa_training_config())
    if qsa_training_config() != expected_qsa:
        raise RuntimeError("Q38 worker QSA policy differs from composed contract")
    runtime = contract["runtime"]
    read_bound_json(runtime["path"], runtime["sha256"])
    if runtime_manifest is not None and (
        Path(runtime["path"]).expanduser().resolve() != Path(runtime_manifest).expanduser().resolve()
    ):
        raise RuntimeError("Q38 worker runtime differs from composed contract")
    verify_runtime(runtime["path"], report_dir=report_dir)
    if contract.get("nvshmem") is not None:
        raise RuntimeError(
            "Q38 legacy custom NVSHMEM contracts are retired; use native SymmetricMemory P2P"
        )
    checkpoint = contract["checkpoint"]
    return verify_checkpoint_receipt(checkpoint["path"], checkpoint["sha256"], model_path)
