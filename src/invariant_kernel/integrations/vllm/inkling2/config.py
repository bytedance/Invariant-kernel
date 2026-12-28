# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM configuration contract, KV-cache enforcement, and V2 sampler wiring for Inkling-2.

Enforces the frozen Inkling-2-Small batch-invariant rollout contract when
``VLLM_BATCH_INVARIANT=1``:

1. Forces ``kv_cache_dtype="bfloat16"`` (overriding ``auto``) and fails closed
   if a caller explicitly requests FP8/FP16 or any non-BF16 KV cache.
2. Preserves ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` CUDA Graphs by
   disabling upstream breakable-cudagraph downgrades and registering Inkling-2's
   stateful attention and paged ShortConv splitting ops.
3. Explicitly disables ``seq_parallel_paths`` (upstream vLLM's linear-rank
   reduce-scatter / ``conv_mix`` breaks canonical BF16 binary-tree ``0-ULP``
   parity with training).
4. Defines and registers ``INKLING2_V2_SAMPLER_CONFIG`` (``vocab_size=200058``,
   ``final_logit_softcapping=30.0``, FP32 LM head) into ``sampling_v2``,
   wrapping V2 ``sampler`` and ``prompt_logprobs_worker`` with exact SM100
   ``launch_sm100_selected_logprobs`` reductions.
5. Hooks ``Worker.sleep`` / ``Worker.wake_up`` so frozen Perception Encoder ViT
   weights (``0.61 GiB``) are preserved across RL ``sleep(level=2)`` /
   ``wake_up()`` cycles without being re-published by the trainer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig


INKLING2_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Inkling2ForConditionalGeneration",
        "Inkling2ForCausalLM",
    }
)
INKLING2_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "inkling2",
        "inkling2_text",
        "inkling2_model",
    }
)

INKLING2_V2_VOCAB_SIZE: int = 200_058
INKLING2_PADDED_VOCAB_SIZE: int = 201_024
INKLING2_FINAL_LOGIT_SOFTCAP: float = 30.0
INKLING2_HEAD_DTYPE: str = "float32"
INKLING2_SEQ_PARALLEL_PATHS: bool = False

INKLING2_ATTN_SPLITTING_OP: str = "vllm::inkling2_invariant_attention"
INKLING2_SCONV_SPLITTING_OP: str = "vllm::inkling2_invariant_sconv"
INKLING2_SPLITTING_OPS: tuple[str, ...] = (
    INKLING2_ATTN_SPLITTING_OP,
    INKLING2_SCONV_SPLITTING_OP,
)

_SUPPORTED_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)
_KV_BLOCK_SIZE_MULTIPLE: int = 16
_REQUIRED_INDUCTOR_CONFIG: dict[str, object] = {
    "fallback_by_default": False,
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
}

_CONFIG_INSTALLED: bool = False


@dataclass(frozen=True)
class Inkling2V2SamplerConfig:
    """Typed V2 0-ULP sampler config for Inkling-2 (duck-compatible with ``InvariantV2SamplerConfig``)."""

    model_name: str = "inkling2"
    vocab_size: int = INKLING2_V2_VOCAB_SIZE
    max_contiguous_4: bool = True
    scalar_topk_when_single: bool = True
    suppress_token_ids: tuple[int, ...] = ()
    use_gemma4_log_softmax: bool = False
    allow_prompt_logprobs: bool = False
    final_logit_softcapping: float = INKLING2_FINAL_LOGIT_SOFTCAP
    head_dtype: str = INKLING2_HEAD_DTYPE


INKLING2_V2_SAMPLER_CONFIG = Inkling2V2SamplerConfig()


def register_inkling2_v2_sampler_config() -> Inkling2V2SamplerConfig:
    """Register ``INKLING2_V2_SAMPLER_CONFIG`` into ``sampling_v2._V2_SAMPLER_CONFIGS``."""
    from invariant_kernel.integrations.vllm import sampling_v2

    sampling_v2._V2_SAMPLER_CONFIGS["inkling2"] = INKLING2_V2_SAMPLER_CONFIG  # type: ignore[assignment]
    return INKLING2_V2_SAMPLER_CONFIG


def _cfg_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def resolve_inkling2_text_config(config: Any) -> Any:
    """Extract the text config from an Inkling-2 MM config, text config, or dict."""
    if config is None:
        raise ValueError("Inkling-2 config must not be None")
    text = _cfg_get(config, "text_config")
    if text is not None:
        return text
    get_text = getattr(config, "get_text_config", None)
    if callable(get_text):
        resolved = get_text()
        if resolved is not None:
            return resolved
    return config


def resolve_inkling2_vision_config(config: Any) -> Any | None:
    """Extract optional ``vision_config`` from an Inkling-2 multimodal config."""
    if config is None:
        return None
    return _cfg_get(config, "vision_config")


def resolve_inkling2_vocab_sizes(text_config: Any) -> tuple[int, int]:
    """Return ``(padded_vocab_size, unpadded_vocab_size)`` across HF and vLLM configs.

    In HF ``Inkling2TextConfig`` and ``config.json``:
      ``vocab_size == 201024``, ``unpadded_vocab_size == 200058``.
    In vLLM ``Inkling2ModelConfig``:
      ``padded_vocab_size == 201024``, ``vocab_size == 200058``,
      ``unpadded_vocab_size == 200058``.
    """
    padded = _cfg_get(text_config, "padded_vocab_size")
    vocab = _cfg_get(text_config, "vocab_size")
    unpadded = _cfg_get(text_config, "unpadded_vocab_size")

    if padded is not None:
        padded_int = int(padded)
        unpadded_int = int(unpadded if unpadded is not None else (vocab if vocab is not None else padded_int))
    elif vocab is not None:
        padded_int = int(vocab)
        unpadded_int = int(unpadded if unpadded is not None else padded_int)
    elif unpadded is not None:
        padded_int = int(unpadded)
        unpadded_int = int(unpadded)
    else:
        padded_int = INKLING2_PADDED_VOCAB_SIZE
        unpadded_int = INKLING2_V2_VOCAB_SIZE

    if unpadded_int <= 0 or padded_int < unpadded_int:
        raise ValueError(
            f"Invalid Inkling-2 vocab sizes: padded={padded_int}, unpadded={unpadded_int}"
        )
    return padded_int, unpadded_int


def resolve_inkling2_layer_types(
    text_config: Any,
) -> tuple[list[bool], list[int], list[int]]:
    """Return ``(is_local_flags, local_layer_ids, full_layer_ids)`` for every layer.

    Supports both checkpoint / vLLM ``local_layer_ids`` and HF ``layer_types``
    (``"hybrid_sliding"`` vs ``"hybrid"`` / ``"full_attention"``), falling back
    to the canonical ``n_layers_per_attn_res_block`` schedule when neither is
    explicitly populated.
    """
    num_layers = int(_cfg_get(text_config, "num_hidden_layers", 48))
    if num_layers <= 0:
        raise ValueError(f"Inkling-2 num_hidden_layers must be positive, got {num_layers}")

    raw_local_ids = _cfg_get(text_config, "local_layer_ids")
    raw_layer_types = _cfg_get(text_config, "layer_types")

    if raw_layer_types is not None and len(raw_layer_types) > 0:
        if len(raw_layer_types) != num_layers:
            raise ValueError(
                f"Inkling-2 layer_types length {len(raw_layer_types)} != "
                f"num_hidden_layers {num_layers}"
            )
        is_local = []
        for idx, kind in enumerate(raw_layer_types):
            norm = str(kind).strip().lower()
            if norm in ("hybrid_sliding", "sliding_attention", "local", "swa"):
                is_local.append(True)
            elif norm in ("hybrid", "full_attention", "full", "global"):
                is_local.append(False)
            else:
                raise ValueError(
                    f"Unsupported Inkling-2 layer_types[{idx}]={kind!r}"
                )
    elif raw_local_ids is not None and len(raw_local_ids) > 0:
        local_set = {int(idx) for idx in raw_local_ids}
        invalid = [idx for idx in local_set if idx < 0 or idx >= num_layers]
        if invalid:
            raise ValueError(
                f"Inkling-2 local_layer_ids out of range [0, {num_layers}): {sorted(invalid)}"
            )
        is_local = [idx in local_set for idx in range(num_layers)]
    else:
        block_size = int(_cfg_get(text_config, "n_layers_per_attn_res_block", 6))
        if block_size <= 0:
            raise ValueError(
                f"Inkling-2 n_layers_per_attn_res_block must be positive, got {block_size}"
            )
        is_local = [((idx + 1) % block_size) != 0 for idx in range(num_layers)]

    local_ids = [idx for idx, flag in enumerate(is_local) if flag]
    full_ids = [idx for idx, flag in enumerate(is_local) if not flag]
    return is_local, local_ids, full_ids


def inkling2_fp8_policy(vllm_config: Any) -> tuple[bool, bool]:
    """Read typed FP8/MXFP8 W8A8 expert policy from ``vllm_config`` (zero env knobs).

    Returns ``(fp8_w8a8, use_ue8m0)``:
    - Honors explicit ``additional_config["inkling2_fp8_w8a8"]`` if present.
    - Otherwise enables FP8/MXFP8 W8A8 UE8M0 automatically when the checkpoint
      declares MXFP8 quantization (``quant_config`` or ``hf_config.quantization_config``),
      and defaults to BF16 control mode on unquantized checkpoints.
    """
    add_cfg = getattr(vllm_config, "additional_config", None) or {}
    use_ue8m0 = bool(add_cfg.get("inkling2_fp8_use_ue8m0", True))
    if "inkling2_fp8_w8a8" in add_cfg:
        return bool(add_cfg["inkling2_fp8_w8a8"]), use_ue8m0

    quant_cfg = getattr(vllm_config, "quant_config", None)
    if quant_cfg is not None:
        mxfp8_weights = getattr(quant_cfg, "mxfp8_weights", None)
        if mxfp8_weights or getattr(quant_cfg, "get_name", lambda: None)() == "inkling2":
            return True, use_ue8m0

    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = None if model_cfg is None else getattr(model_cfg, "hf_config", None)
    hf_quant = _cfg_get(hf_cfg, "quantization_config")
    if isinstance(hf_quant, Mapping):
        if str(hf_quant.get("quant_method", "")).lower() in ("fp8", "mxfp8", "inkling2"):
            return True, use_ue8m0

    # Mixed NVFP4 + MXFP8 Inkling-2 checkpoints (quant_method="inkling2") declare their
    # per-tensor groups solely in hf_quant_config.json with quantization_config=None in config.json.
    model_path = None if model_cfg is None else getattr(model_cfg, "model", None)
    if isinstance(model_path, (str, Path)):
        qfile = Path(model_path) / "hf_quant_config.json"
        if qfile.is_file():
            try:
                qdata = json.loads(qfile.read_text(encoding="utf-8"))
                if str(qdata.get("quant_method", "")).lower() in ("fp8", "mxfp8", "inkling2"):
                    return True, use_ue8m0
            except Exception:
                pass

    return False, use_ue8m0


def _enforce_inkling2_bfloat16_kv_cache(vllm_config: Any) -> None:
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
            "Inkling-2 batch-invariant rollout requires kv_cache_dtype='bfloat16' "
            f"(received {cache_dtype!r}); FP8/FP16 KV caches break 0-ULP "
            "P==D==F invariance and are rejected."
        )


def _enforce_inkling2_no_seq_parallel(vllm_config: Any) -> None:
    """Disable ``seq_parallel_paths`` and fail closed if explicitly requested."""
    add_cfg = getattr(vllm_config, "additional_config", None)
    if isinstance(add_cfg, Mapping):
        for key in ("seq_parallel_paths", "inkling2_seq_parallel_paths"):
            if add_cfg.get(key) is True:
                raise ValueError(
                    f"Inkling-2 batch-invariant rollout disables seq_parallel_paths "
                    f"(received {key}=True); linear-rank reduce-scatter breaks "
                    "canonical BF16 binary-tree 0-ULP parity."
                )
        if isinstance(add_cfg, dict):
            add_cfg["inkling2_seq_parallel_paths"] = False


def _enforce_inkling2_fp32_head_dtype(vllm_config: Any) -> None:
    """Ensure FP32 LM-head output dtype metadata is set on model/HF configs."""
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return
    hf_cfg = getattr(model_cfg, "hf_config", None)
    if hf_cfg is not None:
        existing = _cfg_get(hf_cfg, "head_dtype")
        if existing is not None and str(existing).lower() not in ("float32", "fp32", "torch.float32"):
            raise ValueError(
                f"Inkling-2 batch-invariant rollout requires FP32 LM head, got head_dtype={existing!r}"
            )
        if not isinstance(hf_cfg, Mapping):
            try:
                setattr(hf_cfg, "head_dtype", INKLING2_HEAD_DTYPE)
            except Exception:
                pass


def _enforce_inkling2_sleep_preserve_visual(vllm_config: Any) -> None:
    """Register ``visual.*`` in ``sleep_preserve_parameter_names`` when vLLM supports it."""
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None or not hasattr(model_cfg, "sleep_preserve_parameter_names"):
        return
    hf_cfg = getattr(model_cfg, "hf_config", None)
    if hf_cfg is not None and getattr(hf_cfg, "vision_config", None) is None:
        return
    mm_cfg = getattr(model_cfg, "multimodal_config", None)
    if mm_cfg is not None and getattr(mm_cfg, "limit_per_prompt", None) == {"image": 0}:
        return
    existing = getattr(model_cfg, "sleep_preserve_parameter_names", None)
    names = [p for p in (existing or ()) if p != "visual."]
    if "visual.*" not in names:
        names.append("visual.*")
    try:
        model_cfg.sleep_preserve_parameter_names = names
    except Exception:
        pass


def _register_inkling2_splitting_ops(vllm_config: Any) -> None:
    """Ensure Inkling-2 stateful splitting ops are registered in ``compilation_config``."""
    from invariant_kernel.integrations.vllm.compilation import (
        register_vllm_splitting_ops,
    )

    register_vllm_splitting_ops(
        vllm_config,
        INKLING2_SPLITTING_OPS,
        default_kv_ops=("vllm::unified_kv_cache_update",),
    )


class Inkling2InvariantConfig:
    """vLLM ``MODELS_CONFIG_MAP`` verifier/updater for invariant Inkling-2 models."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        import torch

        _enforce_inkling2_bfloat16_kv_cache(vllm_config)
        _enforce_inkling2_no_seq_parallel(vllm_config)
        _enforce_inkling2_fp32_head_dtype(vllm_config)
        _enforce_inkling2_sleep_preserve_visual(vllm_config)
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is not None:
            dtype = getattr(model_config, "dtype", None)
            if dtype is not None and dtype is not torch.bfloat16:
                raise ValueError(
                    "Inkling-2 batch-invariant rollout requires model dtype=torch.bfloat16, "
                    f"got {dtype!r}"
                )
        _register_inkling2_splitting_ops(vllm_config)


def validate_inkling2_contract(vllm_config: VllmConfig) -> None:
    """Fail closed when any frozen Inkling-2 batch-invariant rollout requirement is violated."""
    import torch
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError(
            "Batch-invariant Inkling-2 rollout requires VLLM_BATCH_INVARIANT=1"
        )

    model_config = vllm_config.model_config
    hf_config = getattr(model_config, "hf_config", None)
    text_config = resolve_inkling2_text_config(
        getattr(model_config, "hf_text_config", None) or hf_config
    )
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config

    model_type = _cfg_get(hf_config, "model_type") or _cfg_get(text_config, "model_type")
    archs = set(getattr(model_config, "architectures", None) or ())
    if model_type not in INKLING2_MODEL_TYPES and not (archs & INKLING2_ARCHITECTURES):
        raise ValueError(
            f"Expected Inkling-2 model_type in {sorted(INKLING2_MODEL_TYPES)} or "
            f"architectures in {sorted(INKLING2_ARCHITECTURES)}, got "
            f"model_type={model_type!r}, architectures={sorted(archs)!r}"
        )

    if model_config.dtype is not torch.bfloat16:
        raise ValueError(
            f"Inkling-2 batch-invariant rollout requires bfloat16 weights, got {model_config.dtype!r}"
        )
    if cache_config.cache_dtype != "bfloat16":
        raise ValueError(
            "Inkling-2 batch-invariant rollout requires kv_cache_dtype='bfloat16', "
            f"got {cache_config.cache_dtype!r}"
        )

    block_size = getattr(cache_config, "block_size", None)
    if (
        block_size is None
        or int(block_size) <= 0
        or int(block_size) % _KV_BLOCK_SIZE_MULTIPLE != 0
    ):
        raise ValueError(
            "Inkling-2 batch-invariant rollout requires KV cache block_size to be a "
            f"positive multiple of {_KV_BLOCK_SIZE_MULTIPLE}, got {block_size!r}"
        )

    _enforce_inkling2_no_seq_parallel(vllm_config)
    _enforce_inkling2_fp32_head_dtype(vllm_config)

    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "Inkling-2 batch-invariant rollout does not support speculative decoding / MTP "
            "(speculative_config must be None)"
        )
    if getattr(vllm_config, "lora_config", None) is not None:
        raise ValueError(
            "Inkling-2 batch-invariant rollout does not support LoRA (lora_config must be None)"
        )
    if getattr(model_config, "enable_prompt_embeds", False):
        raise ValueError("Inkling-2 batch-invariant rollout does not support prompt embeddings")

    if _cfg_get(text_config, "tie_word_embeddings", False):
        raise ValueError("Inkling-2 batch-invariant rollout requires tie_word_embeddings=False")
    if _cfg_get(text_config, "pre_norm_pre_affine", False) or _cfg_get(
        text_config, "final_norm_pre_affine", False
    ):
        raise ValueError("Inkling-2 pre-affine norms are not supported")
    if not _cfg_get(text_config, "use_value_norm_no_gamma", True):
        raise ValueError("Inkling-2 batch-invariant rollout requires use_value_norm_no_gamma=True")
    if _cfg_get(text_config, "loop_config", None) is not None:
        raise ValueError("Inkling-2 looped checkpoints (loop_config != None) are not supported")
    if int(_cfg_get(text_config, "n_shared_experts", 0) or 0) != 0:
        raise ValueError("Inkling-2 batch-invariant rollout requires n_shared_experts=0")
    if not _cfg_get(text_config, "use_gate_bias", True):
        raise ValueError("Inkling-2 batch-invariant rollout requires use_gate_bias=True")

    sconv_k = int(
        _cfg_get(text_config, "sconv_kernel_size", _cfg_get(text_config, "conv_kernel_size", 4))
    )
    if sconv_k != 4:
        raise ValueError(f"Inkling-2 batch-invariant rollout requires sconv_kernel_size=4, got {sconv_k}")

    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1)
    if pp_size > 1:
        raise ValueError(
            "Inkling-2 batch-invariant rollout does not support pipeline parallelism "
            f"(pipeline_parallel_size={pp_size} > 1)"
        )

    tp_size = int(getattr(parallel_config, "tensor_parallel_size", 1))
    if tp_size not in _SUPPORTED_TP_SIZES:
        raise ValueError(
            f"Inkling-2 batch-invariant rollout requires tensor_parallel_size in "
            f"{_SUPPORTED_TP_SIZES}, got {tp_size}"
        )

    num_heads = int(_cfg_get(text_config, "num_attention_heads"))
    num_kv_heads = int(_cfg_get(text_config, "num_key_value_heads"))
    num_experts = int(
        _cfg_get(text_config, "n_routed_experts", _cfg_get(text_config, "num_local_experts", 384))
    )
    if num_heads % tp_size != 0 or num_kv_heads % tp_size != 0:
        raise ValueError(
            f"Inkling-2 attention heads ({num_heads}Q/{num_kv_heads}KV) must be divisible "
            f"by tp_size={tp_size}"
        )
    if num_experts % tp_size != 0:
        raise ValueError(
            f"Inkling-2 n_routed_experts={num_experts} must be divisible by tp_size={tp_size}"
        )

    resolve_inkling2_vocab_sizes(text_config)
    resolve_inkling2_layer_types(text_config)

    if not getattr(model_config, "enforce_eager", False):
        comp = getattr(vllm_config, "compilation_config", None)
        if comp is None:
            raise ValueError(
                "Inkling-2 batch-invariant rollout requires compilation_config when enforce_eager=False"
            )
        comp_mode = getattr(comp, "mode", None)
        comp_mode_val = getattr(comp_mode, "value", comp_mode)
        if comp_mode_val != 3:
            raise ValueError(
                "Inkling-2 batch-invariant rollout requires VLLM_COMPILE (mode=3), "
                f"got compilation_config.mode={comp_mode!r}"
            )
        comp_backend = getattr(comp, "backend", None)
        if comp_backend not in (None, "", "inductor"):
            raise ValueError(
                "Inkling-2 batch-invariant rollout requires compilation backend='inductor', "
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
                "Inkling-2 batch-invariant rollout requires cudagraph_mode='FULL_AND_PIECEWISE', "
                f"got {cg_mode!r}"
            )
        splitting_ops = getattr(comp, "splitting_ops", None)
        if splitting_ops is not None:
            missing_ops = [op for op in INKLING2_SPLITTING_OPS if op not in splitting_ops]
            if missing_ops:
                raise ValueError(
                    "Inkling-2 batch-invariant rollout compilation_config.splitting_ops "
                    f"is missing required splitting ops: {missing_ops}"
                )
        inductor_cfg = getattr(comp, "inductor_compile_config", None)
        if isinstance(inductor_cfg, dict):
            for key, required in _REQUIRED_INDUCTOR_CONFIG.items():
                if key in inductor_cfg and inductor_cfg[key] != required:
                    raise ValueError(
                        "Inkling-2 batch-invariant rollout compilation_config."
                        f"inductor_compile_config[{key!r}]={inductor_cfg[key]!r} "
                        f"conflicts with required {required!r}"
                    )


def _is_invariant_inkling2_vllm_config(cfg: Any) -> bool:
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        return False
    model_cfg = getattr(cfg, "model_config", None)
    if model_cfg is None:
        return False
    archs = set(getattr(model_cfg, "architectures", None) or ())
    if archs & INKLING2_ARCHITECTURES:
        return True
    hf_cfg = getattr(model_cfg, "hf_config", None)
    return _cfg_get(hf_cfg, "model_type") in INKLING2_MODEL_TYPES


def _warmup_inkling2_selected_logprobs(device: Any) -> None:
    """Eagerly JIT-compile SM100 selected-logprob kernels for Inkling-2 V=200058 (FP32 head)."""
    import torch

    from invariant_kernel.integrations.vllm.sampling_v2 import (
        warmup_v2_selected_logprobs,
    )

    warmup_v2_selected_logprobs(
        device,
        vocab_size=INKLING2_V2_VOCAB_SIZE,
        sampler_config=INKLING2_V2_SAMPLER_CONFIG,
        dtypes=(torch.float32, torch.bfloat16),
    )


def _cleanup_inkling2_worker_before_sleep(worker: Any, level: int = 1) -> None:
    """Snapshot frozen ViT weights and clear eager scratch before vLLM sleep."""
    from invariant_kernel.integrations.vllm.sampling_v2 import (
        cleanup_v2_worker_before_sleep,
    )

    cleanup_v2_worker_before_sleep(worker, level=level, call_model_hook=True)


def _restore_inkling2_worker_after_wake_up(
    worker: Any, tags: list[str] | None = None
) -> None:
    """Restore frozen ViT weights in-place after vLLM ``wake_up()``."""
    from invariant_kernel.integrations.vllm.sampling_v2 import (
        restore_v2_worker_after_wake_up,
    )

    restore_v2_worker_after_wake_up(worker, tags=tags)


def install_inkling2_vllm_config() -> bool:
    """Install Inkling-2's invariant vLLM config hook, CG guard, V2 sampler & sleep/wake hooks.

    Called by ``integrations/vllm/plugin.py::register`` strictly when
    ``VLLM_BATCH_INVARIANT=1``. Leaves untouched/default vLLM runs unaffected.
    """
    global _CONFIG_INSTALLED
    if _CONFIG_INSTALLED:
        return True

    # Register INKLING2_V2_SAMPLER_CONFIG into sampling_v2 even on CPU-only environments.
    try:
        register_inkling2_v2_sampler_config()
    except Exception:
        pass

    try:
        from vllm.model_executor.models import config as models_config
    except (ImportError, ModuleNotFoundError):
        return False

    from invariant_kernel.integrations.vllm.compilation import (
        install_breakable_cudagraph_guard,
    )

    base_cls = getattr(models_config, "VerifyAndUpdateConfig", object)
    if issubclass(Inkling2InvariantConfig, base_cls):
        config_updater_cls: type[Any] = Inkling2InvariantConfig
    else:

        class _BoundInkling2InvariantConfig(Inkling2InvariantConfig, base_cls):
            pass

        _BoundInkling2InvariantConfig.__name__ = "Inkling2InvariantConfig"
        config_updater_cls = _BoundInkling2InvariantConfig

    for arch in sorted(INKLING2_ARCHITECTURES):
        models_config.MODELS_CONFIG_MAP[arch] = config_updater_cls

    install_breakable_cudagraph_guard(
        _is_invariant_inkling2_vllm_config,
        guard_marker="_inkling2_mode3_guard",
    )

    # Wire V2 0-ULP sampler & prompt-logprobs worker for Inkling-2 (V=200058, FP32 head).
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except (ImportError, ModuleNotFoundError):
        GPUModelRunner = None  # type: ignore[assignment]
    if GPUModelRunner is not None:
        orig_load_model = getattr(GPUModelRunner, "load_model", None)
        if orig_load_model is not None and not getattr(
            orig_load_model, "_inkling2_v2_sampler_patched", False
        ):

            def _inkling2_load_model(self, *args, **kwargs):
                res = orig_load_model(self, *args, **kwargs)
                if _is_invariant_inkling2_vllm_config(getattr(self, "vllm_config", None)):
                    from invariant_kernel.integrations.vllm.sampling_v2 import (
                        wrap_v2_prompt_logprobs_worker,
                        wrap_v2_sampler,
                    )

                    register_inkling2_v2_sampler_config()
                    if getattr(self, "sampler", None) is not None:
                        self.sampler = wrap_v2_sampler(
                            self.sampler, config=INKLING2_V2_SAMPLER_CONFIG  # type: ignore[arg-type]
                        )
                    if getattr(self, "prompt_logprobs_worker", None) is not None:
                        self.prompt_logprobs_worker = wrap_v2_prompt_logprobs_worker(
                            self.prompt_logprobs_worker,
                            config=INKLING2_V2_SAMPLER_CONFIG,  # type: ignore[arg-type]
                            sampler=getattr(self, "sampler", None),
                        )
                    _warmup_inkling2_selected_logprobs(getattr(self, "device", None))
                return res

            _inkling2_load_model._inkling2_v2_sampler_patched = True  # type: ignore[attr-defined]
            GPUModelRunner.load_model = _inkling2_load_model

    # Preserve frozen ViT weights and clear eager scratch across RL sleep(level=2)/wake_up().
    try:
        from vllm.v1.worker.gpu_worker import Worker as _VllmGpuWorker
    except (ImportError, ModuleNotFoundError):
        _VllmGpuWorker = None  # type: ignore[assignment]
    if _VllmGpuWorker is not None:
        orig_sleep = getattr(_VllmGpuWorker, "sleep", None)
        if orig_sleep is not None and not getattr(
            orig_sleep, "_inkling2_sleep_cleanup_patched", False
        ):

            def _inkling2_sleep(self, level: int = 1, *args, **kwargs):
                if _is_invariant_inkling2_vllm_config(getattr(self, "vllm_config", None)):
                    _cleanup_inkling2_worker_before_sleep(self, level=level)
                return orig_sleep(self, level, *args, **kwargs)

            _inkling2_sleep._inkling2_sleep_cleanup_patched = True  # type: ignore[attr-defined]
            _VllmGpuWorker.sleep = _inkling2_sleep

        orig_wake_up = getattr(_VllmGpuWorker, "wake_up", None)
        if orig_wake_up is not None and not getattr(
            orig_wake_up, "_inkling2_wake_restore_patched", False
        ):

            def _inkling2_wake_up(self, tags: list[str] | None = None, *args, **kwargs):
                res = orig_wake_up(self, tags=tags, *args, **kwargs)
                if _is_invariant_inkling2_vllm_config(getattr(self, "vllm_config", None)):
                    _restore_inkling2_worker_after_wake_up(self, tags=tags)
                return res

            _inkling2_wake_up._inkling2_wake_restore_patched = True  # type: ignore[attr-defined]
            _VllmGpuWorker.wake_up = _inkling2_wake_up

    _CONFIG_INSTALLED = True
    return True


__all__ = [
    "INKLING2_ARCHITECTURES",
    "INKLING2_ATTN_SPLITTING_OP",
    "INKLING2_FINAL_LOGIT_SOFTCAP",
    "INKLING2_HEAD_DTYPE",
    "INKLING2_MODEL_TYPES",
    "INKLING2_PADDED_VOCAB_SIZE",
    "INKLING2_SCONV_SPLITTING_OP",
    "INKLING2_SEQ_PARALLEL_PATHS",
    "INKLING2_SPLITTING_OPS",
    "INKLING2_V2_SAMPLER_CONFIG",
    "INKLING2_V2_VOCAB_SIZE",
    "Inkling2InvariantConfig",
    "Inkling2V2SamplerConfig",
    "inkling2_fp8_policy",
    "install_inkling2_vllm_config",
    "register_inkling2_v2_sampler_config",
    "resolve_inkling2_layer_types",
    "resolve_inkling2_text_config",
    "resolve_inkling2_vision_config",
    "resolve_inkling2_vocab_sizes",
    "validate_inkling2_contract",
]
