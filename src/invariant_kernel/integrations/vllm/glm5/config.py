# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM 0.32.0 configuration contract and KV-cache enforcement for GLM-5.3.

Enforces the frozen GLM-5.3 batch-invariant rollout contract when
``VLLM_BATCH_INVARIANT=1``:

1. Forces ``kv_cache_dtype="bfloat16"`` (overriding upstream vLLM SM100's
   ``auto -> fp8_e4m3`` default for ``GlmMoeDsaForCausalLM``) and fails closed
   if a caller explicitly requests FP8 or any non-BF16 KV cache.
2. Preserves ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` CUDA Graphs by
   disabling upstream vLLM 0.32.0's breakable-cudagraph default (which would
   otherwise downgrade ``GlmMoeDsaForCausalLM`` to ``CompilationMode.NONE``).
3. Registers GLM-5.3's two stateful splitting ops
   (``vllm::glm5_invariant_indexer``, ``vllm::glm5_invariant_sparse_mla``) into
   the instance's ``compilation_config.splitting_ops`` without mutating other
   models' compiler policies.
4. Reads FP8 W8A8 opt-in strictly from ``vllm_config.additional_config``
   (``glm5_fp8_w8a8``, ``glm5_fp8_use_ue8m0``) with zero non-I/O env switches.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig


GLM5_ARCHITECTURES: frozenset[str] = frozenset({"GlmMoeDsaForCausalLM"})
GLM5_MODEL_TYPE: str = "glm_moe_dsa"
GLM5_INDEXER_SPLITTING_OP: str = "vllm::glm5_invariant_indexer"
GLM5_SPARSE_MLA_SPLITTING_OP: str = "vllm::glm5_invariant_sparse_mla"
GLM5_SPLITTING_OPS: tuple[str, ...] = (
    GLM5_INDEXER_SPLITTING_OP,
    GLM5_SPARSE_MLA_SPLITTING_OP,
)
_FP8_BLOCK_SIZE: int = 128
_SUPPORTED_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)
_KV_BLOCK_SIZE_MULTIPLE: int = 16
_REQUIRED_INDUCTOR_CONFIG: dict[str, object] = {
    "fallback_by_default": False,
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
}

_CONFIG_INSTALLED: bool = False


def glm5_fp8_policy(vllm_config: Any) -> tuple[bool, bool]:
    """Read typed FP8 W8A8 opt-in flags from ``vllm_config.additional_config``.

    Zero non-I/O environment variables are consulted (docs/implementation/knobs.md).
    """
    cfg = getattr(vllm_config, "additional_config", None) or {}
    return (
        bool(cfg.get("glm5_fp8_w8a8", False)),
        bool(cfg.get("glm5_fp8_use_ue8m0", True)),
    )


def resolve_glm5_rope_theta(config: Any) -> float:
    """Resolve RoPE base theta from ``rope_parameters`` or ``rope_theta``."""
    rope_params = getattr(config, "rope_parameters", None)
    if isinstance(rope_params, dict) and rope_params.get("rope_theta") is not None:
        return float(rope_params["rope_theta"])
    return float(getattr(config, "rope_theta", 8_000_000.0))


def compute_glm5_mla_scale(config: Any) -> float:
    """Compute exact GLM-5.3 MLA softmax scale matching VeOmni ``yarn_apply_mscale``."""
    qk_head_dim = int(
        getattr(config, "qk_head_dim", None)
        or (int(config.qk_nope_head_dim) + int(config.qk_rope_head_dim))
    )
    scale = float(qk_head_dim) ** -0.5
    rope_params = getattr(config, "rope_parameters", None)
    if not isinstance(rope_params, dict):
        rope_params = getattr(config, "rope_scaling", None)
    if isinstance(rope_params, dict) and rope_params.get("rope_type") == "yarn":
        factor = float(rope_params.get("factor", 1.0))
        mscale_all_dim = float(rope_params.get("mscale_all_dim", 0.0))
        if factor > 1.0 and mscale_all_dim > 0.0:
            mscale = 0.1 * mscale_all_dim * math.log(factor) + 1.0
            scale = scale * mscale * mscale
    return float(scale)


def resolve_glm5_layer_types(config: Any) -> tuple[list[str], list[str]]:
    """Return validated ``(indexer_types, mlp_layer_types)`` for every decoder layer."""
    num_layers = int(config.num_hidden_layers)
    raw_indexer_types = getattr(config, "indexer_types", None)
    if raw_indexer_types is not None:
        indexer_types = [str(kind) for kind in raw_indexer_types]
    else:
        skip_offset = int(getattr(config, "index_skip_topk_offset", 0) or 0)
        topk_freq = int(getattr(config, "index_topk_freq", 1) or 1)
        indexer_types = []
        for idx in range(num_layers):
            if idx < skip_offset or topk_freq <= 1 or ((idx - skip_offset) % topk_freq == 0):
                indexer_types.append("full")
            else:
                indexer_types.append("shared")

    raw_mlp_types = getattr(config, "mlp_layer_types", None)
    if raw_mlp_types is not None:
        mlp_layer_types = [str(kind) for kind in raw_mlp_types]
    else:
        first_k_dense = int(getattr(config, "first_k_dense_replace", 0) or 0)
        n_routed = int(getattr(config, "n_routed_experts", 0) or 0)
        mlp_layer_types = [
            "dense" if (idx < first_k_dense or n_routed <= 0) else "sparse"
            for idx in range(num_layers)
        ]

    if len(indexer_types) != num_layers:
        raise ValueError(
            f"GLM-5.3 indexer_types length {len(indexer_types)} != "
            f"num_hidden_layers {num_layers}"
        )
    if len(mlp_layer_types) != num_layers:
        raise ValueError(
            f"GLM-5.3 mlp_layer_types length {len(mlp_layer_types)} != "
            f"num_hidden_layers {num_layers}"
        )
    for idx, kind in enumerate(indexer_types):
        if kind not in ("full", "shared"):
            raise ValueError(
                f"GLM-5.3 indexer_types[{idx}] must be 'full' or 'shared', got {kind!r}"
            )
    if num_layers > 0 and indexer_types[0] != "full":
        raise ValueError(
            f"GLM-5.3 IndexShare requires indexer_types[0] == 'full', got {indexer_types[0]!r}"
        )
    for idx, kind in enumerate(mlp_layer_types):
        if kind not in ("dense", "sparse"):
            raise ValueError(
                f"GLM-5.3 mlp_layer_types[{idx}] must be 'dense' or 'sparse', got {kind!r}"
            )
    return indexer_types, mlp_layer_types


def _enforce_glm5_bfloat16_kv_cache(vllm_config: Any) -> None:
    """Force ``auto -> bfloat16`` and fail closed on any non-BF16 KV cache dtype."""
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None:
        return
    cache_dtype = getattr(cache_config, "cache_dtype", "auto")
    if cache_dtype == "auto":
        cache_config.cache_dtype = "bfloat16"
        return
    if cache_dtype != "bfloat16":
        raise ValueError(
            "GLM-5.3 batch-invariant rollout requires kv_cache_dtype='bfloat16' "
            f"(received {cache_dtype!r}); FP8/quantized KV caches break 0-ULP "
            "P==D==F invariance and are rejected."
        )


def _register_glm5_splitting_ops(vllm_config: Any) -> None:
    """Ensure GLM-5.3 stateful ops are included in this config's splitting_ops."""
    comp = getattr(vllm_config, "compilation_config", None)
    if comp is None:
        return
    splitting_ops = getattr(comp, "splitting_ops", None)
    if splitting_ops is None or len(splitting_ops) == 0:
        base_ops = list(getattr(comp, "_attention_ops", ()))
        for kv_op in (
            "vllm::unified_kv_cache_update",
            "vllm::unified_mla_kv_cache_update",
        ):
            if kv_op not in base_ops:
                base_ops.append(kv_op)
        for glm_op in GLM5_SPLITTING_OPS:
            if glm_op not in base_ops:
                base_ops.append(glm_op)
        comp.splitting_ops = base_ops
    else:
        updated = list(splitting_ops)
        for glm_op in GLM5_SPLITTING_OPS:
            if glm_op not in updated:
                updated.append(glm_op)
        comp.splitting_ops = updated


class GlmMoeDsaInvariantConfig:
    """vLLM ``MODELS_CONFIG_MAP`` verifier/updater for invariant ``GlmMoeDsaForCausalLM``."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        import torch

        _enforce_glm5_bfloat16_kv_cache(vllm_config)
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is not None:
            dtype = getattr(model_config, "dtype", None)
            if dtype is not None and dtype is not torch.bfloat16:
                raise ValueError(
                    "GLM-5.3 batch-invariant rollout requires model dtype=torch.bfloat16, "
                    f"got {dtype!r}"
                )
        _register_glm5_splitting_ops(vllm_config)


def validate_glm5_contract(vllm_config: VllmConfig) -> None:
    """Fail closed when any frozen GLM-5.3 batch-invariant contract requirement is violated."""
    import torch
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError(
            "Batch-invariant GlmMoeDsaForCausalLM requires VLLM_BATCH_INVARIANT=1"
        )

    model_config = vllm_config.model_config
    config = getattr(model_config, "hf_text_config", None) or model_config.hf_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config

    if getattr(config, "model_type", None) != GLM5_MODEL_TYPE:
        raise ValueError(
            f"Expected GLM-5.3 model_type={GLM5_MODEL_TYPE!r}, "
            f"got {getattr(config, 'model_type', None)!r}"
        )
    if model_config.dtype is not torch.bfloat16:
        raise ValueError(
            f"GLM-5.3 batch-invariant rollout requires bfloat16 weights, got {model_config.dtype!r}"
        )
    if cache_config.cache_dtype != "bfloat16":
        raise ValueError(
            "GLM-5.3 batch-invariant rollout requires kv_cache_dtype='bfloat16', "
            f"got {cache_config.cache_dtype!r}"
        )
    block_size = getattr(cache_config, "block_size", None)
    if (
        block_size is None
        or int(block_size) <= 0
        or int(block_size) % _KV_BLOCK_SIZE_MULTIPLE != 0
    ):
        raise ValueError(
            "GLM-5.3 batch-invariant rollout requires KV cache block_size to be a "
            f"positive multiple of {_KV_BLOCK_SIZE_MULTIPLE}, got {block_size!r}"
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "GLM-5.3 batch-invariant rollout does not support speculative decoding "
            "(speculative_config must be None)"
        )
    if getattr(vllm_config, "lora_config", None) is not None:
        raise ValueError(
            "GLM-5.3 batch-invariant rollout does not support LoRA "
            "(lora_config must be None)"
        )
    if getattr(model_config, "quantization", None) is not None:
        raise ValueError(
            "GLM-5.3 batch-invariant rollout owns FP8 W8A8 via "
            "additional_config={'glm5_fp8_w8a8': True} and does not accept "
            f"external vLLM quantization={model_config.quantization!r}"
        )
    if getattr(config, "tie_word_embeddings", False):
        raise ValueError("GLM-5.3 batch-invariant rollout requires tie_word_embeddings=False")
    if getattr(config, "attention_bias", False) or getattr(config, "mlp_bias", False):
        raise ValueError("GLM-5.3 batch-invariant rollout requires attention_bias=False and mlp_bias=False")
    if getattr(config, "q_lora_rank", None) is None:
        raise ValueError("GLM-5.3 batch-invariant rollout requires MLA q_lora_rank != None")

    n_shared = int(getattr(config, "n_shared_experts", 0) or 0)
    if n_shared < 1:
        raise ValueError(
            f"GLM-5.3 batch-invariant rollout requires n_shared_experts >= 1, got {n_shared}"
        )

    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1)
    if pp_size > 1:
        raise ValueError(
            "GLM-5.3 batch-invariant rollout does not support pipeline parallelism "
            f"(pipeline_parallel_size={pp_size} > 1)"
        )

    tp_size = int(getattr(parallel_config, "tensor_parallel_size", 1))
    num_heads = int(config.num_attention_heads)
    if tp_size not in _SUPPORTED_TP_SIZES:
        raise ValueError(
            f"GLM-5.3 batch-invariant rollout requires tensor_parallel_size in "
            f"{_SUPPORTED_TP_SIZES}, got {tp_size}"
        )
    if num_heads % tp_size != 0:
        raise ValueError(
            f"GLM-5.3 num_attention_heads={num_heads} must be divisible by tp_size={tp_size}"
        )

    if not getattr(model_config, "enforce_eager", False):
        comp = getattr(vllm_config, "compilation_config", None)
        if comp is None:
            raise ValueError(
                "GLM-5.3 batch-invariant rollout requires compilation_config when enforce_eager=False"
            )
        comp_mode = getattr(comp, "mode", None)
        comp_mode_val = getattr(comp_mode, "value", comp_mode)
        if comp_mode_val != 3:
            raise ValueError(
                "GLM-5.3 batch-invariant rollout requires VLLM_COMPILE (mode=3), "
                f"got compilation_config.mode={comp_mode!r}"
            )
        comp_backend = getattr(comp, "backend", None)
        if comp_backend not in (None, "", "inductor"):
            raise ValueError(
                "GLM-5.3 batch-invariant rollout requires compilation backend='inductor', "
                f"got {comp_backend!r}"
            )
        cg_mode = getattr(comp, "cudagraph_mode", None)
        cg_name = (
            ""
            if cg_mode is None
            else getattr(cg_mode, "name", str(cg_mode)).rsplit(".", 1)[-1].upper()
        )
        if cg_name != "FULL_AND_PIECEWISE":
            raise ValueError(
                "GLM-5.3 batch-invariant rollout requires cudagraph_mode='FULL_AND_PIECEWISE', "
                f"got {cg_mode!r}"
            )
        splitting_ops = getattr(comp, "splitting_ops", None)
        if splitting_ops is not None:
            missing_ops = [op for op in GLM5_SPLITTING_OPS if op not in splitting_ops]
            if missing_ops:
                raise ValueError(
                    "GLM-5.3 batch-invariant rollout compilation_config.splitting_ops "
                    f"is missing required splitting ops: {missing_ops}"
                )
        inductor_cfg = getattr(comp, "inductor_compile_config", None)
        if isinstance(inductor_cfg, dict):
            for key, required in _REQUIRED_INDUCTOR_CONFIG.items():
                if key in inductor_cfg and inductor_cfg[key] != required:
                    raise ValueError(
                        "GLM-5.3 batch-invariant rollout compilation_config."
                        f"inductor_compile_config[{key!r}]={inductor_cfg[key]!r} "
                        f"conflicts with required {required!r}"
                    )

    indexer_types, mlp_layer_types = resolve_glm5_layer_types(config)
    del indexer_types

    fp8_w8a8, _ = glm5_fp8_policy(vllm_config)
    if fp8_w8a8:
        hidden_size = int(config.hidden_size)
        q_lora_rank = int(config.q_lora_rank)
        qk_head_dim = int(config.qk_nope_head_dim) + int(config.qk_rope_head_dim)
        v_head_dim = int(config.v_head_dim)
        local_heads = num_heads // tp_size
        checks: list[tuple[str, int, int]] = [
            ("q_a_proj", q_lora_rank, hidden_size),
            ("q_b_proj", local_heads * qk_head_dim, q_lora_rank),
            ("o_proj", hidden_size, local_heads * v_head_dim),
        ]
        if "dense" in mlp_layer_types:
            inter = int(config.intermediate_size)
            if inter % tp_size != 0:
                raise ValueError(
                    f"GLM-5.3 intermediate_size={inter} must be divisible by tp_size={tp_size}"
                )
            checks.append(("dense_mlp.gate_proj", inter // tp_size, hidden_size))
            checks.append(("dense_mlp.down_proj", hidden_size, inter // tp_size))
        if "sparse" in mlp_layer_types:
            moe_inter = int(config.moe_intermediate_size)
            sh_inter = moe_inter * n_shared
            if sh_inter % tp_size != 0:
                raise ValueError(
                    f"GLM-5.3 shared_experts intermediate={sh_inter} must be divisible by tp_size={tp_size}"
                )
            checks.append(("shared_experts.gate_proj", sh_inter // tp_size, hidden_size))
            checks.append(("shared_experts.down_proj", hidden_size, sh_inter // tp_size))
            enable_ep = bool(getattr(parallel_config, "enable_expert_parallel", False))
            local_moe_inter = moe_inter if enable_ep else (moe_inter // tp_size)
            if not enable_ep and moe_inter % tp_size != 0:
                raise ValueError(
                    f"GLM-5.3 moe_intermediate_size={moe_inter} must be divisible by tp_size={tp_size}"
                )
            checks.append(("experts.gate_up_proj", 2 * local_moe_inter, hidden_size))
            checks.append(("experts.down_proj", hidden_size, local_moe_inter))

        for name, n_dim, k_dim in checks:
            if k_dim % _FP8_BLOCK_SIZE != 0 or n_dim % _FP8_BLOCK_SIZE != 0:
                raise ValueError(
                    f"GLM-5.3 FP8 W8A8 leaf {name} requires 128-aligned (N, K), "
                    f"got ({n_dim}, {k_dim}) at tp_size={tp_size}"
                )


def _is_invariant_glm5_vllm_config(cfg: Any) -> bool:
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        return False
    model_cfg = getattr(cfg, "model_config", None)
    if model_cfg is None:
        return False
    archs = set(getattr(model_cfg, "architectures", None) or ())
    return bool(archs & GLM5_ARCHITECTURES)


def _warmup_glm5_selected_logprobs(device: Any) -> None:
    """Eagerly JIT-compile SM100 selected-logprob kernels for GLM-5.3 V=154880.

    Uses temporary unpooled tensors (``workspace=None``) so no persistent GPU
    allocations are captured inside vLLM's ``CuMemAllocator(tag='weights')``
    scope during ``load_model``.
    """
    import torch

    from invariant_kernel.integrations.vllm.sampling_v2 import (
        GLM5_V2_SAMPLER_CONFIG,
        GLM5_V2_VOCAB_SIZE,
    )
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        launch_sm100_selected_logprobs,
    )

    if device is None:
        return
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available() or not is_sm100(dev):
        return

    with torch.no_grad():
        ids_1 = torch.zeros((16,), dtype=torch.int64, device=dev)
        out_1 = torch.empty((16,), dtype=torch.float32, device=dev)
        ids_2 = torch.zeros((16, 2), dtype=torch.int64, device=dev)
        out_2 = torch.empty((16, 2), dtype=torch.float32, device=dev)
        for dtype in (torch.bfloat16, torch.float32):
            logits_buf = torch.zeros((16, GLM5_V2_VOCAB_SIZE), dtype=dtype, device=dev)
            for rows in (1, 2, 16):
                launch_sm100_selected_logprobs(
                    logits_buf[:rows],
                    ids_1[:rows],
                    out_1[:rows],
                    num_token_ids=1,
                    max_contiguous_4=GLM5_V2_SAMPLER_CONFIG.max_contiguous_4,
                    scalar_topk=GLM5_V2_SAMPLER_CONFIG.scalar_topk_when_single,
                    workspace=None,
                )
                launch_sm100_selected_logprobs(
                    logits_buf[:rows],
                    ids_2[:rows],
                    out_2[:rows],
                    num_token_ids=2,
                    max_contiguous_4=GLM5_V2_SAMPLER_CONFIG.max_contiguous_4,
                    scalar_topk=False,
                    workspace=None,
                )
            del logits_buf
        del ids_1, out_1, ids_2, out_2


def _cleanup_glm5_worker_before_sleep(worker: Any) -> None:
    """Release eager sampler/FP8 scratch references before vLLM sleep suspends memory."""
    runner = getattr(worker, "model_runner", None)
    if runner is not None:
        sampler = getattr(runner, "sampler", None)
        if sampler is not None and hasattr(sampler, "clear_workspace"):
            sampler.clear_workspace()
        prompt_worker = getattr(runner, "prompt_logprobs_worker", None)
        if prompt_worker is not None and hasattr(prompt_worker, "clear_workspace"):
            prompt_worker.clear_workspace()

    from invariant_kernel.kernels.common.fp8.quant import clear_fp8_stream_scratch

    clear_fp8_stream_scratch()


def install_glm5_vllm_config() -> bool:
    """Install GLM-5.3's invariant vLLM config hook, breakable-CG guard, sampler & sleep hooks.

    Called by ``integrations/vllm/plugin.py::register`` strictly when
    ``VLLM_BATCH_INVARIANT=1``. Leaves upstream ``GlmMoeDsaForCausalLM``'s
    config class untouched so non-invariant runs and smoke checks keep stock
    behavior.
    """
    global _CONFIG_INSTALLED
    if _CONFIG_INSTALLED:
        return True

    try:
        from vllm.model_executor.models import config as models_config
    except (ImportError, ModuleNotFoundError):
        return False

    from invariant_kernel.integrations.vllm.compilation import (
        install_breakable_cudagraph_guard,
    )

    # Subclass VerifyAndUpdateConfig dynamically so isinstance/issubclass checks pass.
    base_cls = getattr(models_config, "VerifyAndUpdateConfig", object)
    if issubclass(GlmMoeDsaInvariantConfig, base_cls):
        config_updater_cls: type[Any] = GlmMoeDsaInvariantConfig
    else:

        class _BoundGlmMoeDsaInvariantConfig(GlmMoeDsaInvariantConfig, base_cls):
            pass

        _BoundGlmMoeDsaInvariantConfig.__name__ = "GlmMoeDsaInvariantConfig"
        config_updater_cls = _BoundGlmMoeDsaInvariantConfig

    models_config.MODELS_CONFIG_MAP["GlmMoeDsaForCausalLM"] = config_updater_cls

    # Prevent vLLM 0.32.0 from forcing breakable CUDA graphs (CompilationMode.NONE)
    # on batch-invariant GlmMoeDsaForCausalLM; we run VLLM_COMPILE (mode=3) +
    # FULL_AND_PIECEWISE CUDA Graphs directly.
    install_breakable_cudagraph_guard(
        _is_invariant_glm5_vllm_config,
        guard_marker="_glm5_mode3_guard",
    )

    # Install GLM-5.3's 0-ULP V2 sampler & prompt-logprobs wrappers so vLLM rollout
    # computes selected-token and prompt log-probabilities with the exact same SM100
    # reduction kernel (`launch_sm100_selected_logprobs`, `max_contiguous_4=True`) as training,
    # and warm up V=154880 Triton specializations so live decode never hits first-token JIT.
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except (ImportError, ModuleNotFoundError):
        GPUModelRunner = None  # type: ignore[assignment]
    if GPUModelRunner is not None:
        orig_load_model = getattr(GPUModelRunner, "load_model", None)
        if orig_load_model is not None and not getattr(
            orig_load_model, "_glm5_v2_sampler_patched", False
        ):

            def _glm5_load_model(self, *args, **kwargs):
                res = orig_load_model(self, *args, **kwargs)
                if _is_invariant_glm5_vllm_config(getattr(self, "vllm_config", None)):
                    from invariant_kernel.integrations.vllm.sampling_v2 import (
                        GLM5_V2_SAMPLER_CONFIG,
                        wrap_v2_prompt_logprobs_worker,
                        wrap_v2_sampler,
                    )

                    if getattr(self, "sampler", None) is not None:
                        self.sampler = wrap_v2_sampler(
                            self.sampler, config=GLM5_V2_SAMPLER_CONFIG
                        )
                    if getattr(self, "prompt_logprobs_worker", None) is not None:
                        self.prompt_logprobs_worker = wrap_v2_prompt_logprobs_worker(
                            self.prompt_logprobs_worker,
                            config=GLM5_V2_SAMPLER_CONFIG,
                            sampler=getattr(self, "sampler", None),
                        )
                    _warmup_glm5_selected_logprobs(getattr(self, "device", None))
                return res

            _glm5_load_model._glm5_v2_sampler_patched = True  # type: ignore[attr-defined]
            GPUModelRunner.load_model = _glm5_load_model

    # Clear eager sampler & FP8 per-stream scratch before vLLM sleep suspends pools
    # so caching-allocator scratch blocks are reclaimed cleanly across RL sleep/wake.
    try:
        from vllm.v1.worker.gpu_worker import Worker as _VllmGpuWorker
    except (ImportError, ModuleNotFoundError):
        _VllmGpuWorker = None  # type: ignore[assignment]
    if _VllmGpuWorker is not None:
        orig_sleep = getattr(_VllmGpuWorker, "sleep", None)
        if orig_sleep is not None and not getattr(
            orig_sleep, "_glm5_sleep_cleanup_patched", False
        ):

            def _glm5_sleep(self, *args, **kwargs):
                if _is_invariant_glm5_vllm_config(getattr(self, "vllm_config", None)):
                    _cleanup_glm5_worker_before_sleep(self)
                return orig_sleep(self, *args, **kwargs)

            _glm5_sleep._glm5_sleep_cleanup_patched = True  # type: ignore[attr-defined]
            _VllmGpuWorker.sleep = _glm5_sleep

    _CONFIG_INSTALLED = True
    return True


__all__ = [
    "GLM5_ARCHITECTURES",
    "GLM5_INDEXER_SPLITTING_OP",
    "GLM5_MODEL_TYPE",
    "GLM5_SPARSE_MLA_SPLITTING_OP",
    "GLM5_SPLITTING_OPS",
    "GlmMoeDsaInvariantConfig",
    "compute_glm5_mla_scale",
    "glm5_fp8_policy",
    "install_glm5_vllm_config",
    "resolve_glm5_layer_types",
    "resolve_glm5_rope_theta",
    "validate_glm5_contract",
]
