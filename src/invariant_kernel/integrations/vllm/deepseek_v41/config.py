# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM 0.35 configuration contract, KV-cache & V2 sampler enforcement for DeepSeek-V4.1-Flash.

Enforces the frozen DeepSeek-V4.1-Flash-1214 batch-invariant rollout contract
when ``VLLM_BATCH_INVARIANT=1``:

1. **Neutralizes upstream quantization rewrite**: intercepts
   ``MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"]`` (and
   ``"DeepseekV41ForConditionalGeneration"``) before ``ModelConfig._verify_quantization``
   runs so upstream ``DeepseekV4ForCausalLMConfig`` does NOT rewrite
   ``quant_method="deepseek_v4_fp8"`` into non-invariant ``ModelOpt`` /
   ``Mxfp4MoEMethod`` layers. Original checkpoint ``quantization_config`` metadata
   is preserved on ``model_config`` so our invariant weight loader owns
   ``32x32`` UE8M0 FP8, ``1x32`` UE8M0 MXFP4, ``1x32`` UE8M0 FP8 Engram, BF16
   ViT/Aligner, and VeRL live BF16 publication refits cleanly.
2. **BF16 KV cache fail-closed**: forces ``auto -> bfloat16`` and rejects
   ``fp8``, ``fp8_ds_mla``, ``nvfp4_ds_mla``, or any non-BF16 KV cache dtype.
3. **``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` CUDA Graphs**: installs
   the breakable-cudagraph guard and registers opaque splitting ops
   (``vllm::deepseek_v41_invariant_attention``,
   ``vllm::deepseek_v41_invariant_engram_hash``). Disables non-invariant
   sequence-parallel, specialized-decode, and SWA bounded-replay paths.
4. **V2 0-ULP Sampler & Prompt Logprobs**: wraps ``GPUModelRunner.sampler`` and
   ``prompt_logprobs_worker`` with ``DEEPSEEK_V41_V2_SAMPLER_CONFIG``
   (``V=129280``, BF16 LM head matching ``FusedSelectedHeadSpec`` & Stage-2B)
   and warms up ``launch_sm100_selected_logprobs`` using temporary buffers
   outside ``CuMemAllocator(tag='weights')``.
5. **``sleep(level=2)`` / ``wake_up()`` lifecycle**: preserves frozen ViT
   (``vision.*``) and frozen TP-sharded Engram tables
   (``*.engram.embed.*``) across ``sleep(level=2)`` and ``export_trainable_only``
   VeRL weight refits while keeping trainable backbone, Aligner, delimiters, and
   router biases live-updatable in place.
6. **Zero non-I/O env knobs** (Decision 0011): reads FP8 W8A8 and ``kv_round``
   options strictly from ``vllm_config.additional_config`` and checkpoint config.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from invariant_kernel.integrations.vllm.compilation import (
    deepseek_v41_invariant_compilation_config,
)
from invariant_kernel.integrations.vllm.sampling_v2 import (
    InvariantV2SamplerConfig,
)
from invariant_kernel.kernels.deepseek_v41.spec import (
    DEEPSEEK_V41_FLASH_SPEC,
    DeepseekV41ModelSpec,
    is_deepseek_v41_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


DEEPSEEK_V41_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "DeepseekV41ForCausalLM",
        "DeepseekV41ForConditionalGeneration",
    }
)
DEEPSEEK_V41_MODEL_TYPES: frozenset[str] = frozenset({"deepseek_v41", "deepseek_v4"})
DEEPSEEK_V41_V2_VOCAB_SIZE: int = 129_280
DEEPSEEK_V41_HEAD_DTYPE: str = "bfloat16"
DEEPSEEK_V41_SWIGLU_LIMIT: float = 10.0

DEEPSEEK_V41_ATTN_SPLITTING_OP: str = "vllm::deepseek_v41_invariant_attention"
DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP: str = "vllm::deepseek_v41_invariant_engram_hash"
DEEPSEEK_V41_SPLITTING_OPS: tuple[str, ...] = (
    DEEPSEEK_V41_ATTN_SPLITTING_OP,
    DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP,
)

DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS: tuple[str, ...] = (
    "vision.*",
    "*.engram.embed.weight",
    "*.engram.embed.scale",
)

_SUPPORTED_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)
_KV_BLOCK_SIZE_MULTIPLE: int = 16
_FP8_BLOCK_SIZE: int = 128
_REQUIRED_INDUCTOR_CONFIG: dict[str, object] = {
    "fallback_by_default": False,
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
}
_CKPT_QUANT_META_ATTR: str = "_batch_invariant_dsv41_ckpt_quant_config"

DEEPSEEK_V41_V2_SAMPLER_CONFIG = InvariantV2SamplerConfig(
    model_name="deepseek_v41",
    vocab_size=DEEPSEEK_V41_V2_VOCAB_SIZE,
    max_contiguous_4=True,
    scalar_topk_when_single=True,
)

_CONFIG_INSTALLED: bool = False


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        val = cfg.get(key, default)
    else:
        val = getattr(cfg, key, default)
    return default if val is None else val


def register_deepseek_v41_v2_sampler_config() -> InvariantV2SamplerConfig:
    """Register ``deepseek_v41`` in ``sampling_v2._V2_SAMPLER_CONFIGS`` idempotently."""
    from invariant_kernel.integrations.vllm import sampling_v2

    sampling_v2._V2_SAMPLER_CONFIGS["deepseek_v41"] = DEEPSEEK_V41_V2_SAMPLER_CONFIG
    return DEEPSEEK_V41_V2_SAMPLER_CONFIG


def resolve_deepseek_v41_vllm_spec(vllm_config: Any) -> DeepseekV41ModelSpec:
    """Resolve a validated :class:`DeepseekV41ModelSpec` from a ``VllmConfig`` or HF config.

    Supports full 40L production ``DeepSeek-V4.1-Flash-1214``, authentic 6L Tier-B
    checkpoints (with nested ``text_config`` / ``vision_config``), and Tier-A 1-GPU
    tiny test configs while failing closed on non-DeepSeek-V4.1 configs and invalid
    structural invariants (``num_key_value_heads != 1``, non-divisible ``o_groups``,
    mismatched ``compress_ratios`` length, etc.).
    """
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else vllm_config
    if isinstance(hf_cfg, DeepseekV41ModelSpec):
        return hf_cfg
    if not is_deepseek_v41_config(hf_cfg):
        raise ValueError(
            "Config is not a DeepSeek-V4.1 config "
            f"(model_type={_cfg_get(hf_cfg, 'model_type')!r}, "
            f"architectures={_cfg_get(hf_cfg, 'architectures')!r})"
        )

    base = DEEPSEEK_V41_FLASH_SPEC
    text_cfg = _cfg_get(hf_cfg, "text_config") or hf_cfg
    vis_cfg = _cfg_get(hf_cfg, "vision_config") or hf_cfg
    rope_scaling = _cfg_get(text_cfg, "rope_scaling") or _cfg_get(hf_cfg, "rope_scaling")

    num_layers = int(_cfg_get(text_cfg, "num_hidden_layers", base.num_hidden_layers))
    num_nextn = int(_cfg_get(text_cfg, "num_nextn_predict_layers", 0) or 0)
    raw_ratios = _cfg_get(text_cfg, "compress_ratios")
    if raw_ratios is not None:
        raw_ratios_tuple = tuple(int(r) for r in raw_ratios)
        # Official DeepSeek-V4.1 checkpoints append `num_nextn_predict_layers` trailing
        # `0` entries for MTP/DSpark layers (e.g. 40 backbone + 3 MTP = 43 entries).
        if (
            num_nextn > 0
            and len(raw_ratios_tuple) == num_layers + num_nextn
            and all(r == 0 for r in raw_ratios_tuple[num_layers:])
        ):
            compress_ratios = raw_ratios_tuple[:num_layers]
        else:
            compress_ratios = raw_ratios_tuple
    elif num_layers <= len(base.compress_ratios):
        compress_ratios = base.compress_ratios[:num_layers]
    else:
        compress_ratios = base.compress_ratios + (1,) * (num_layers - len(base.compress_ratios))

    raw_kv_src = _cfg_get(text_cfg, "kv_source_layer_ids")
    kv_sources = (
        tuple(int(i) for i in raw_kv_src)
        if raw_kv_src is not None
        else tuple(i for i in base.kv_source_layer_ids if i < num_layers)
    )
    raw_idx_src = _cfg_get(text_cfg, "index_source_layer_ids")
    idx_sources = (
        tuple(int(i) for i in raw_idx_src)
        if raw_idx_src is not None
        else tuple(i for i in base.index_source_layer_ids if i < num_layers)
    )
    raw_engram_layers = _cfg_get(text_cfg, "engram_layer_ids")
    raw_engram_rows = _cfg_get(text_cfg, "engram_num_embeddings")
    if raw_engram_layers is not None:
        engram_layers = tuple(int(i) for i in raw_engram_layers)
        if raw_engram_rows is not None:
            engram_rows = tuple(int(v) for v in raw_engram_rows)
        else:
            engram_rows = base.engram_num_embeddings[: len(engram_layers)]
    else:
        kept = [
            (lid, n_emb)
            for lid, n_emb in zip(base.engram_layer_ids, base.engram_num_embeddings)
            if lid < num_layers
        ]
        engram_layers = tuple(lid for lid, _ in kept)
        engram_rows = (
            tuple(int(v) for v in raw_engram_rows)
            if raw_engram_rows is not None
            else tuple(n_emb for _, n_emb in kept)
        )

    raw_cand_src = _cfg_get(text_cfg, "candidate_source_layer_id")
    if raw_cand_src is not None:
        cand_src = int(raw_cand_src)
    else:
        cand_src = base.candidate_source_layer_id if base.candidate_source_layer_id < num_layers else -1

    raw_dspark_targets = _cfg_get(text_cfg, "dspark_target_layer_ids")
    dspark_targets = (
        tuple(int(i) for i in raw_dspark_targets)
        if raw_dspark_targets is not None
        else tuple(i for i in base.dspark_target_layer_ids if i < num_layers)
    )

    orig_seq_len = int(
        _cfg_get(
            rope_scaling,
            "original_max_position_embeddings",
            _cfg_get(
                text_cfg,
                "original_max_position_embeddings",
                _cfg_get(text_cfg, "original_seq_len", base.original_seq_len),
            ),
        )
    )
    rope_factor = float(
        _cfg_get(
            rope_scaling,
            "factor",
            _cfg_get(text_cfg, "rope_factor", base.rope_factor),
        )
    )
    beta_fast = float(
        _cfg_get(
            rope_scaling,
            "beta_fast",
            _cfg_get(
                text_cfg,
                "rope_beta_fast",
                _cfg_get(text_cfg, "beta_fast", base.beta_fast),
            ),
        )
    )
    beta_slow = float(
        _cfg_get(
            rope_scaling,
            "beta_slow",
            _cfg_get(
                text_cfg,
                "rope_beta_slow",
                _cfg_get(text_cfg, "beta_slow", base.beta_slow),
            ),
        )
    )

    sliding_window = int(_cfg_get(text_cfg, "sliding_window", base.sliding_window))
    mqa_block_k = int(base.mqa_block_k)
    mqa_region_size = int(base.mqa_region_size)
    if sliding_window < mqa_block_k:
        mqa_block_k = sliding_window
        mqa_region_size = sliding_window

    return DeepseekV41ModelSpec(
        vocab_size=int(_cfg_get(text_cfg, "vocab_size", base.vocab_size)),
        hidden_size=int(_cfg_get(text_cfg, "hidden_size", _cfg_get(text_cfg, "dim", base.hidden_size))),
        moe_intermediate_size=int(
            _cfg_get(text_cfg, "moe_intermediate_size", base.moe_intermediate_size)
        ),
        num_hidden_layers=num_layers,
        num_attention_heads=int(_cfg_get(text_cfg, "num_attention_heads", base.num_attention_heads)),
        num_key_value_heads=int(_cfg_get(text_cfg, "num_key_value_heads", base.num_key_value_heads)),
        head_dim=int(_cfg_get(text_cfg, "head_dim", base.head_dim)),
        qk_rope_head_dim=int(_cfg_get(text_cfg, "qk_rope_head_dim", base.qk_rope_head_dim)),
        q_lora_rank=int(_cfg_get(text_cfg, "q_lora_rank", base.q_lora_rank)),
        o_lora_rank=int(_cfg_get(text_cfg, "o_lora_rank", base.o_lora_rank)),
        o_groups=int(_cfg_get(text_cfg, "o_groups", base.o_groups)),
        swiglu_limit=float(_cfg_get(text_cfg, "swiglu_limit", base.swiglu_limit)),
        rms_norm_eps=float(_cfg_get(text_cfg, "rms_norm_eps", base.rms_norm_eps)),
        sliding_window=sliding_window,
        compress_ratios=compress_ratios,
        kv_source_layer_ids=kv_sources,
        index_source_layer_ids=idx_sources,
        index_n_heads=int(_cfg_get(text_cfg, "index_n_heads", base.index_n_heads)),
        index_head_dim=int(_cfg_get(text_cfg, "index_head_dim", base.index_head_dim)),
        index_topk=int(_cfg_get(text_cfg, "index_topk", base.index_topk)),
        candidate_source_layer_id=cand_src,
        candidate_topk_blocks=int(
            _cfg_get(text_cfg, "candidate_topk_blocks", base.candidate_topk_blocks)
        ),
        candidate_block_size=int(
            _cfg_get(text_cfg, "candidate_block_size", base.candidate_block_size)
        ),
        rope_theta=float(_cfg_get(text_cfg, "rope_theta", base.rope_theta)),
        compress_rope_theta=float(
            _cfg_get(text_cfg, "compress_rope_theta", base.compress_rope_theta)
        ),
        original_seq_len=orig_seq_len,
        rope_factor=rope_factor,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        n_routed_experts=int(_cfg_get(text_cfg, "n_routed_experts", base.n_routed_experts)),
        n_shared_experts=int(_cfg_get(text_cfg, "n_shared_experts", base.n_shared_experts)),
        num_experts_per_tok=int(
            _cfg_get(text_cfg, "num_experts_per_tok", base.num_experts_per_tok)
        ),
        routed_scaling_factor=float(
            _cfg_get(text_cfg, "routed_scaling_factor", base.routed_scaling_factor)
        ),
        scoring_func=str(_cfg_get(text_cfg, "scoring_func", base.scoring_func)),
        topk_method=str(_cfg_get(text_cfg, "topk_method", base.topk_method)),
        norm_topk_prob=bool(_cfg_get(text_cfg, "norm_topk_prob", base.norm_topk_prob)),
        gate_temp=float(_cfg_get(text_cfg, "gate_temp", base.gate_temp)),
        hc_mult=int(_cfg_get(text_cfg, "hc_mult", base.hc_mult)),
        hc_sinkhorn_iters=int(_cfg_get(text_cfg, "hc_sinkhorn_iters", base.hc_sinkhorn_iters)),
        hc_eps=float(_cfg_get(text_cfg, "hc_eps", base.hc_eps)),
        engram_layer_ids=engram_layers,
        engram_num_embeddings=engram_rows,
        engram_max_ngram_size=int(
            _cfg_get(text_cfg, "engram_max_ngram_size", base.engram_max_ngram_size)
        ),
        engram_vocab_size=int(_cfg_get(text_cfg, "engram_vocab_size", base.engram_vocab_size)),
        engram_n_heads=int(_cfg_get(text_cfg, "engram_n_heads", base.engram_n_heads)),
        engram_head_dim=int(_cfg_get(text_cfg, "engram_head_dim", base.engram_head_dim)),
        engram_compressed_vocab_size=int(
            _cfg_get(text_cfg, "engram_compressed_vocab_size", base.engram_compressed_vocab_size)
        ),
        engram_pad_id=int(
            _cfg_get(
                text_cfg,
                "engram_pad_token_id",
                _cfg_get(text_cfg, "engram_pad_id", base.engram_pad_id),
            )
        ),
        vision_layers=int(
            _cfg_get(
                vis_cfg,
                "num_hidden_layers" if vis_cfg is not hf_cfg else "vision_n_layers",
                _cfg_get(
                    hf_cfg,
                    "vision_n_layers",
                    _cfg_get(hf_cfg, "vision_layers", base.vision_layers),
                ),
            )
        ),
        vision_dim=int(
            _cfg_get(
                vis_cfg,
                "hidden_size" if vis_cfg is not hf_cfg else "vision_dim",
                _cfg_get(hf_cfg, "vision_dim", base.vision_dim),
            )
        ),
        vision_heads=int(
            _cfg_get(
                vis_cfg,
                "num_attention_heads" if vis_cfg is not hf_cfg else "vision_n_heads",
                _cfg_get(
                    hf_cfg,
                    "vision_n_heads",
                    _cfg_get(hf_cfg, "vision_heads", base.vision_heads),
                ),
            )
        ),
        vision_inter=int(
            _cfg_get(
                vis_cfg,
                "intermediate_size" if vis_cfg is not hf_cfg else "vision_inter_dim",
                _cfg_get(
                    hf_cfg,
                    "vision_inter_dim",
                    _cfg_get(hf_cfg, "vision_inter", base.vision_inter),
                ),
            )
        ),
        patch_size=int(
            _cfg_get(
                vis_cfg,
                "patch_size" if vis_cfg is not hf_cfg else "vision_patch_size",
                _cfg_get(
                    hf_cfg,
                    "vision_patch_size",
                    _cfg_get(hf_cfg, "patch_size", base.patch_size),
                ),
            )
        ),
        downsample_ratio=int(
            _cfg_get(
                vis_cfg,
                "downsample_ratio" if vis_cfg is not hf_cfg else "vision_downsample_ratio",
                _cfg_get(
                    hf_cfg,
                    "vision_downsample_ratio",
                    _cfg_get(hf_cfg, "downsample_ratio", base.downsample_ratio),
                ),
            )
        ),
        vision_rope_theta=float(
            _cfg_get(
                vis_cfg,
                "rope_theta" if vis_cfg is not hf_cfg else "vision_rope_theta",
                _cfg_get(hf_cfg, "vision_rope_theta", base.vision_rope_theta),
            )
        ),
        vision_max_n_token=int(
            _cfg_get(
                vis_cfg,
                "max_image_tokens",
                _cfg_get(hf_cfg, "vision_max_n_token", base.vision_max_n_token),
            )
        ),
        vision_min_pixels=int(
            _cfg_get(
                vis_cfg,
                "min_pixels",
                _cfg_get(hf_cfg, "vision_min_pixels", base.vision_min_pixels),
            )
        ),
        image_token_id=int(_cfg_get(hf_cfg, "image_token_id", base.image_token_id)),
        num_nextn_predict_layers=int(
            _cfg_get(text_cfg, "num_nextn_predict_layers", base.num_nextn_predict_layers)
        ),
        dspark_block_size=int(_cfg_get(text_cfg, "dspark_block_size", base.dspark_block_size)),
        dspark_noise_token_id=int(
            _cfg_get(text_cfg, "dspark_noise_token_id", base.dspark_noise_token_id)
        ),
        dspark_target_layer_ids=dspark_targets,
        dspark_markov_rank=int(
            _cfg_get(text_cfg, "dspark_markov_rank", base.dspark_markov_rank)
        ),
        dspark_n_routed_experts=int(
            _cfg_get(text_cfg, "dspark_n_routed_experts", base.dspark_n_routed_experts)
        ),
        dspark_n_activated_experts=int(
            _cfg_get(
                text_cfg,
                "dspark_num_experts_per_tok",
                _cfg_get(text_cfg, "dspark_n_activated_experts", base.dspark_n_activated_experts),
            )
        ),
        mqa_block_k=mqa_block_k,
        mqa_region_size=mqa_region_size,
    )


def _extract_ckpt_quant_config(vllm_config: Any) -> dict[str, Any] | None:
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is not None:
        saved = getattr(model_cfg, _CKPT_QUANT_META_ATTR, None)
        if isinstance(saved, Mapping) and saved:
            return dict(saved)
        hf_cfg = getattr(model_cfg, "hf_config", None)
    else:
        hf_cfg = vllm_config
    for obj in (
        hf_cfg,
        getattr(hf_cfg, "text_config", None),
        getattr(model_cfg, "hf_text_config", None) if model_cfg is not None else None,
    ):
        if obj is None:
            continue
        qcfg = _cfg_get(obj, "quantization_config")
        if isinstance(qcfg, Mapping) and qcfg:
            return dict(qcfg)
    return None


def deepseek_v41_fp8_policy(vllm_config: Any) -> tuple[bool, bool]:
    """Read typed FP8 W8A8 policy from ``additional_config`` or checkpoint metadata.

    Zero non-I/O environment variables are consulted (Decision 0011).
    When ``deepseek_v41_fp8_w8a8`` is omitted from ``additional_config``,
    quantized official checkpoints (``quantization_config`` present with FP8/MXFP4
    metadata) default to FP8 W8A8 UE8M0 enabled, while plain BF16 checkpoints
    default to BF16 control mode.
    """
    add_cfg = getattr(vllm_config, "additional_config", None)
    if not isinstance(add_cfg, Mapping):
        add_cfg = {}
    use_ue8m0 = bool(add_cfg.get("deepseek_v41_fp8_use_ue8m0", True))
    if "deepseek_v41_fp8_w8a8" in add_cfg and add_cfg["deepseek_v41_fp8_w8a8"] is not None:
        return bool(add_cfg["deepseek_v41_fp8_w8a8"]), use_ue8m0

    qcfg = _extract_ckpt_quant_config(vllm_config)
    if qcfg:
        qmethod = str(qcfg.get("quant_method", "")).lower()
        qfmt = str(qcfg.get("fmt", "")).lower()
        if any(tok in qmethod for tok in ("fp8", "mxfp", "deepseek_v4")) or "e4m3" in qfmt:
            return True, use_ue8m0
    return False, use_ue8m0


def deepseek_v41_kv_round_policy(vllm_config: Any) -> bool:
    """Return whether ``kv_round`` fake-quantization is enabled via ``additional_config``."""
    add_cfg = getattr(vllm_config, "additional_config", None)
    if not isinstance(add_cfg, Mapping):
        return False
    return bool(add_cfg.get("deepseek_v41_enable_kv_round", False))


def _is_invariant_deepseek_v41_vllm_config(cfg: Any) -> bool:
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        return False
    model_cfg = getattr(cfg, "model_config", None)
    if model_cfg is None:
        return False
    archs = set(getattr(model_cfg, "architectures", None) or ())
    if archs & DEEPSEEK_V41_ARCHITECTURES:
        return True
    hf_cfg = getattr(model_cfg, "hf_config", None)
    return is_deepseek_v41_config(hf_cfg)


def _enforce_bfloat16_kv_cache(vllm_config: Any) -> None:
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None:
        return
    cache_dtype = getattr(cache_config, "cache_dtype", "auto")
    if cache_dtype == "auto":
        cache_config.cache_dtype = "bfloat16"
        return
    if cache_dtype != "bfloat16":
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout requires kv_cache_dtype='bfloat16' "
            f"(received {cache_dtype!r}); FP8/FP4/packed KV caches break 0-ULP "
            "P==D==F invariance and are rejected."
        )


def _enforce_sleep_preserve_parameters(vllm_config: Any) -> None:
    """Register frozen ViT and frozen Engram table globs for ``sleep(level=2)``."""
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None or not hasattr(model_cfg, "sleep_preserve_parameter_names"):
        return
    existing = list(getattr(model_cfg, "sleep_preserve_parameter_names", None) or ())
    for pat in DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS:
        if pat not in existing:
            existing.append(pat)
    try:
        model_cfg.sleep_preserve_parameter_names = existing
    except Exception:
        pass


def _enforce_bf16_head_dtype(vllm_config: Any) -> None:
    """Keep LM head & V2 sampler aligned on BF16 logits (matching Stage-2B & FusedSelectedHeadSpec)."""
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return
    if hasattr(model_cfg, "head_dtype"):
        import torch

        cur = getattr(model_cfg, "head_dtype", None)
        if cur is None or cur is torch.float32:
            try:
                model_cfg.head_dtype = torch.bfloat16
            except Exception:
                pass
    hf_cfg = getattr(model_cfg, "hf_config", None)
    if hf_cfg is not None and not isinstance(hf_cfg, Mapping):
        try:
            setattr(hf_cfg, "head_dtype", DEEPSEEK_V41_HEAD_DTYPE)
        except Exception:
            pass


def _register_deepseek_v41_splitting_ops(vllm_config: Any) -> None:
    from invariant_kernel.integrations.vllm.compilation import (
        register_vllm_splitting_ops,
    )

    register_vllm_splitting_ops(vllm_config, DEEPSEEK_V41_SPLITTING_OPS)


class DeepseekV41InvariantConfig:
    """vLLM ``MODELS_CONFIG_MAP`` verifier/updater for invariant ``DeepseekV41ForCausalLM``."""

    @staticmethod
    def verify_and_update_model_config(model_config: Any) -> None:
        """Neutralize upstream ``deepseek_v4_fp8`` auto-rewrite before ``_verify_quantization``.

        Preserves the checkpoint's original ``quantization_config`` on
        ``model_config._batch_invariant_dsv41_ckpt_quant_config`` so our 0-ULP
        weight loader owns FP8/MXFP4 dequantization & re-quantization cleanly.
        """
        hf_cfg = getattr(model_config, "hf_config", None)
        hf_text = getattr(model_config, "hf_text_config", None)
        arch_cfg = getattr(model_config, "model_arch_config", None)
        saved_qcfg: dict[str, Any] | None = None
        for obj in (hf_cfg, hf_text, arch_cfg):
            if obj is None:
                continue
            qcfg = getattr(obj, "quantization_config", None)
            if isinstance(qcfg, Mapping) and qcfg:
                if saved_qcfg is None:
                    saved_qcfg = dict(qcfg)
                try:
                    setattr(obj, "quantization_config", None)
                except Exception:
                    pass
        if saved_qcfg is not None:
            try:
                setattr(model_config, _CKPT_QUANT_META_ATTR, saved_qcfg)
            except Exception:
                pass

        # Clear auto-detected external quantization method; fail closed if user
        # explicitly passed an incompatible external quantization backend.
        cur_quant = getattr(model_config, "quantization", None)
        if cur_quant in ("fp8", "deepseek_v4_fp8", "mxfp4"):
            try:
                model_config.quantization = None
            except Exception:
                pass

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        import torch

        _enforce_bfloat16_kv_cache(vllm_config)
        _enforce_bf16_head_dtype(vllm_config)
        _enforce_sleep_preserve_parameters(vllm_config)

        model_config = getattr(vllm_config, "model_config", None)
        if model_config is not None:
            dtype = getattr(model_config, "dtype", None)
            if dtype is not None and dtype is not torch.bfloat16:
                raise ValueError(
                    "DeepSeek-V4.1 batch-invariant rollout requires model dtype=torch.bfloat16, "
                    f"got {dtype!r}"
                )

        # Disable non-invariant upstream vLLM 0.35 decode/replay fast paths.
        cache_config = getattr(vllm_config, "cache_config", None)
        if cache_config is not None and getattr(cache_config, "swa_bounded_replay", False):
            try:
                cache_config.swa_bounded_replay = False
            except Exception:
                pass

        attn_cfg = getattr(vllm_config, "attention_config", None)
        if attn_cfg is not None and getattr(attn_cfg, "indexer_sparse_logits", False):
            try:
                attn_cfg.indexer_sparse_logits = False
            except Exception:
                pass

        parallel_cfg = getattr(vllm_config, "parallel_config", None)
        if parallel_cfg is not None:
            if getattr(parallel_cfg, "enable_hc_sp", False):
                raise ValueError(
                    "DeepSeek-V4.1 batch-invariant rollout does not support "
                    "enable_hc_sp=True (breaks canonical TP binary-tree 0-ULP parity)."
                )
            if getattr(parallel_cfg, "use_ubatching", False):
                raise ValueError(
                    "DeepSeek-V4.1 batch-invariant rollout does not support use_ubatching=True."
                )

        _register_deepseek_v41_splitting_ops(vllm_config)


def validate_deepseek_v41_contract(vllm_config: VllmConfig) -> DeepseekV41ModelSpec:
    """Fail closed when any frozen DeepSeek-V4.1 batch-invariant requirement is violated."""
    import torch
    import vllm.envs as envs

    if not envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError(
            "Batch-invariant DeepseekV41ForCausalLM requires VLLM_BATCH_INVARIANT=1"
        )

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    spec = resolve_deepseek_v41_vllm_spec(vllm_config)

    if model_config.dtype is not torch.bfloat16:
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout requires bfloat16 weights, "
            f"got {model_config.dtype!r}"
        )
    if cache_config.cache_dtype != "bfloat16":
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout requires kv_cache_dtype='bfloat16', "
            f"got {cache_config.cache_dtype!r}"
        )
    block_size = getattr(cache_config, "block_size", None)
    if (
        block_size is None
        or int(block_size) <= 0
        or int(block_size) % _KV_BLOCK_SIZE_MULTIPLE != 0
    ):
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout requires KV cache block_size to be a "
            f"positive multiple of {_KV_BLOCK_SIZE_MULTIPLE}, got {block_size!r}"
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout does not support speculative decoding "
            "(speculative_config must be None)"
        )
    if getattr(vllm_config, "lora_config", None) is not None:
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout does not support LoRA "
            "(lora_config must be None)"
        )
    ext_quant = getattr(model_config, "quantization", None)
    if ext_quant is not None:
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout owns FP8/MXFP4 quantization directly "
            f"and does not accept external vLLM quantization={ext_quant!r}"
        )

    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1)
    if pp_size > 1:
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout does not support pipeline parallelism "
            f"(pipeline_parallel_size={pp_size} > 1)"
        )
    pcp_size = int(getattr(parallel_config, "prefill_context_parallel_size", 1) or 1)
    if pcp_size > 1:
        raise ValueError(
            "DeepSeek-V4.1 batch-invariant rollout does not support prefill context parallelism "
            f"(prefill_context_parallel_size={pcp_size} > 1)"
        )

    tp_size = int(getattr(parallel_config, "tensor_parallel_size", 1))
    if tp_size not in _SUPPORTED_TP_SIZES:
        raise ValueError(
            f"DeepSeek-V4.1 batch-invariant rollout requires tensor_parallel_size in "
            f"{_SUPPORTED_TP_SIZES}, got {tp_size}"
        )
    if spec.num_attention_heads % tp_size != 0:
        raise ValueError(
            f"DeepSeek-V4.1 num_attention_heads={spec.num_attention_heads} not divisible by tp_size={tp_size}"
        )
    if spec.o_groups % tp_size != 0:
        raise ValueError(
            f"DeepSeek-V4.1 o_groups={spec.o_groups} not divisible by tp_size={tp_size}"
        )
    if spec.n_routed_experts % tp_size != 0:
        raise ValueError(
            f"DeepSeek-V4.1 n_routed_experts={spec.n_routed_experts} not divisible by tp_size={tp_size}"
        )
    if spec.vocab_size % tp_size != 0:
        raise ValueError(
            f"DeepSeek-V4.1 vocab_size={spec.vocab_size} not divisible by tp_size={tp_size}"
        )
    if spec.engram_layer_ids and spec.engram_n_hash_cols % tp_size != 0:
        raise ValueError(
            f"DeepSeek-V4.1 engram_n_hash_cols={spec.engram_n_hash_cols} not divisible by tp_size={tp_size}"
        )

    if not getattr(model_config, "enforce_eager", False):
        comp = getattr(vllm_config, "compilation_config", None)
        if comp is None:
            raise ValueError(
                "DeepSeek-V4.1 batch-invariant rollout requires compilation_config "
                "when enforce_eager=False"
            )
        comp_mode = getattr(comp, "mode", None)
        comp_mode_val = getattr(comp_mode, "value", comp_mode)
        if comp_mode_val != 3:
            raise ValueError(
                "DeepSeek-V4.1 batch-invariant rollout requires VLLM_COMPILE (mode=3), "
                f"got compilation_config.mode={comp_mode!r}"
            )
        comp_backend = getattr(comp, "backend", None)
        if comp_backend not in (None, "", "inductor"):
            raise ValueError(
                "DeepSeek-V4.1 batch-invariant rollout requires compilation backend='inductor', "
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
                "DeepSeek-V4.1 batch-invariant rollout requires cudagraph_mode='FULL_AND_PIECEWISE', "
                f"got {cg_mode!r}"
            )
        splitting_ops = getattr(comp, "splitting_ops", None)
        if splitting_ops is not None:
            missing_ops = [op for op in DEEPSEEK_V41_SPLITTING_OPS if op not in splitting_ops]
            if missing_ops:
                raise ValueError(
                    "DeepSeek-V4.1 batch-invariant rollout compilation_config.splitting_ops "
                    f"is missing required splitting ops: {missing_ops}"
                )
        inductor_cfg = getattr(comp, "inductor_compile_config", None)
        if isinstance(inductor_cfg, dict):
            for key, required in _REQUIRED_INDUCTOR_CONFIG.items():
                if key in inductor_cfg and inductor_cfg[key] != required:
                    raise ValueError(
                        "DeepSeek-V4.1 batch-invariant rollout compilation_config."
                        f"inductor_compile_config[{key!r}]={inductor_cfg[key]!r} "
                        f"conflicts with required {required!r}"
                    )

    fp8_w8a8, _ = deepseek_v41_fp8_policy(vllm_config)
    if fp8_w8a8:
        local_heads = spec.local_heads(tp_size)
        local_groups = spec.local_o_groups(tp_size)
        checks: list[tuple[str, int, int]] = [
            ("wq_a", spec.q_lora_rank, spec.hidden_size),
            ("wkv", spec.head_dim, spec.hidden_size),
            ("wq_b", local_heads * spec.head_dim, spec.q_lora_rank),
            ("wo_a", local_groups * spec.o_lora_rank, spec.o_in_features_per_group),
            ("wo_b", spec.hidden_size, local_groups * spec.o_lora_rank),
            ("experts.w13", 2 * spec.moe_intermediate_size, spec.hidden_size),
            ("experts.w2", spec.hidden_size, spec.moe_intermediate_size),
        ]
        if spec.n_shared_experts > 0:
            sh_inter = spec.moe_intermediate_size * spec.n_shared_experts
            checks.append(("shared_experts.w13", 2 * sh_inter, spec.hidden_size))
            checks.append(("shared_experts.w2", spec.hidden_size, sh_inter))
        for name, n_dim, k_dim in checks:
            if k_dim % _FP8_BLOCK_SIZE != 0 or n_dim % _FP8_BLOCK_SIZE != 0:
                raise ValueError(
                    f"DeepSeek-V4.1 FP8 W8A8 leaf {name} requires 128-aligned (N, K), "
                    f"got ({n_dim}, {k_dim}) at tp_size={tp_size}"
                )

    return spec


def _warmup_deepseek_v41_selected_logprobs(device: Any) -> None:
    """Eagerly JIT-compile SM100 selected-logprob kernels for V=129280 (BF16 head)."""
    import torch

    from invariant_kernel.integrations.vllm.sampling_v2 import (
        warmup_v2_selected_logprobs,
    )

    warmup_v2_selected_logprobs(
        device,
        vocab_size=DEEPSEEK_V41_V2_VOCAB_SIZE,
        sampler_config=DEEPSEEK_V41_V2_SAMPLER_CONFIG,
        dtypes=(torch.bfloat16, torch.float32),
    )


def _cleanup_deepseek_v41_worker_before_sleep(worker: Any, level: int = 1) -> None:
    """Snapshot frozen ViT weights and clear eager scratch before vLLM sleep."""
    from invariant_kernel.integrations.vllm.sampling_v2 import (
        cleanup_v2_worker_before_sleep,
    )

    cleanup_v2_worker_before_sleep(worker, level=level, call_model_hook=True)


def _restore_deepseek_v41_worker_after_wake_up(
    worker: Any, tags: list[str] | None = None
) -> None:
    """Restore frozen ViT/Engram weights in place after vLLM ``wake_up()``."""
    from invariant_kernel.integrations.vllm.sampling_v2 import (
        restore_v2_worker_after_wake_up,
    )

    restore_v2_worker_after_wake_up(worker, tags=tags)


def install_deepseek_v41_vllm_config() -> bool:
    """Install DeepSeek-V4.1's invariant vLLM config hook, CG guard, V2 sampler & sleep hooks.

    Called strictly when ``VLLM_BATCH_INVARIANT=1``. Leaves untouched/default
    vLLM runs unaffected.
    """
    global _CONFIG_INSTALLED
    if _CONFIG_INSTALLED:
        return True

    try:
        register_deepseek_v41_v2_sampler_config()
    except Exception:
        pass

    try:
        from vllm.model_executor.models import config as models_config
    except (ImportError, ModuleNotFoundError):
        return False

    from invariant_kernel.integrations.vllm.compilation import (
        install_breakable_cudagraph_guard,
    )
    from invariant_kernel.integrations.vllm.reload_compat import (
        install_layerwise_reload_clone_guard,
    )

    install_layerwise_reload_clone_guard()

    base_cls = getattr(models_config, "VerifyAndUpdateConfig", object)
    if issubclass(DeepseekV41InvariantConfig, base_cls):
        config_updater_cls: type[Any] = DeepseekV41InvariantConfig
    else:

        class _BoundDeepseekV41InvariantConfig(DeepseekV41InvariantConfig, base_cls):
            pass

        _BoundDeepseekV41InvariantConfig.__name__ = "DeepseekV41InvariantConfig"
        config_updater_cls = _BoundDeepseekV41InvariantConfig

    for arch in sorted(DEEPSEEK_V41_ARCHITECTURES):
        models_config.MODELS_CONFIG_MAP[arch] = config_updater_cls

    install_breakable_cudagraph_guard(
        _is_invariant_deepseek_v41_vllm_config,
        guard_marker="_deepseek_v41_mode3_guard",
    )

    # Wrap V2 sampler & prompt_logprobs_worker with 0-ULP V=129280 reduction.
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except (ImportError, ModuleNotFoundError):
        GPUModelRunner = None  # type: ignore[assignment]
    if GPUModelRunner is not None:
        orig_load_model = getattr(GPUModelRunner, "load_model", None)
        if orig_load_model is not None and not getattr(
            orig_load_model, "_deepseek_v41_v2_sampler_patched", False
        ):

            def _deepseek_v41_load_model(self, *args, **kwargs):
                res = orig_load_model(self, *args, **kwargs)
                if _is_invariant_deepseek_v41_vllm_config(getattr(self, "vllm_config", None)):
                    from invariant_kernel.integrations.vllm.sampling_v2 import (
                        wrap_v2_prompt_logprobs_worker,
                        wrap_v2_sampler,
                    )

                    register_deepseek_v41_v2_sampler_config()
                    if getattr(self, "sampler", None) is not None:
                        self.sampler = wrap_v2_sampler(
                            self.sampler, config=DEEPSEEK_V41_V2_SAMPLER_CONFIG
                        )
                    if getattr(self, "prompt_logprobs_worker", None) is not None:
                        self.prompt_logprobs_worker = wrap_v2_prompt_logprobs_worker(
                            self.prompt_logprobs_worker,
                            config=DEEPSEEK_V41_V2_SAMPLER_CONFIG,
                            sampler=getattr(self, "sampler", None),
                        )
                    _warmup_deepseek_v41_selected_logprobs(getattr(self, "device", None))
                return res

            _deepseek_v41_load_model._deepseek_v41_v2_sampler_patched = True  # type: ignore[attr-defined]
            GPUModelRunner.load_model = _deepseek_v41_load_model

    # Preserve frozen ViT/Engram weights and clear eager scratch across sleep(2)/wake_up().
    try:
        from vllm.v1.worker.gpu_worker import Worker as _VllmGpuWorker
    except (ImportError, ModuleNotFoundError):
        _VllmGpuWorker = None  # type: ignore[assignment]
    if _VllmGpuWorker is not None:
        orig_sleep = getattr(_VllmGpuWorker, "sleep", None)
        if orig_sleep is not None and not getattr(
            orig_sleep, "_deepseek_v41_sleep_cleanup_patched", False
        ):

            def _deepseek_v41_sleep(self, level: int = 1, *args, **kwargs):
                if _is_invariant_deepseek_v41_vllm_config(getattr(self, "vllm_config", None)):
                    _cleanup_deepseek_v41_worker_before_sleep(self, level=level)
                return orig_sleep(self, level, *args, **kwargs)

            _deepseek_v41_sleep._deepseek_v41_sleep_cleanup_patched = True  # type: ignore[attr-defined]
            _VllmGpuWorker.sleep = _deepseek_v41_sleep

        orig_wake_up = getattr(_VllmGpuWorker, "wake_up", None)
        if orig_wake_up is not None and not getattr(
            orig_wake_up, "_deepseek_v41_wake_restore_patched", False
        ):

            def _deepseek_v41_wake_up(self, tags: list[str] | None = None, *args, **kwargs):
                res = orig_wake_up(self, tags=tags, *args, **kwargs)
                if _is_invariant_deepseek_v41_vllm_config(getattr(self, "vllm_config", None)):
                    _restore_deepseek_v41_worker_after_wake_up(self, tags=tags)
                return res

            _deepseek_v41_wake_up._deepseek_v41_wake_restore_patched = True  # type: ignore[attr-defined]
            _VllmGpuWorker.wake_up = _deepseek_v41_wake_up

    _CONFIG_INSTALLED = True
    return True


__all__ = [
    "DEEPSEEK_V41_ARCHITECTURES",
    "DEEPSEEK_V41_ATTN_SPLITTING_OP",
    "DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP",
    "DEEPSEEK_V41_HEAD_DTYPE",
    "DEEPSEEK_V41_MODEL_TYPES",
    "DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS",
    "DEEPSEEK_V41_SPLITTING_OPS",
    "DEEPSEEK_V41_SWIGLU_LIMIT",
    "DEEPSEEK_V41_V2_SAMPLER_CONFIG",
    "DEEPSEEK_V41_V2_VOCAB_SIZE",
    "DeepseekV41InvariantConfig",
    "deepseek_v41_fp8_policy",
    "deepseek_v41_invariant_compilation_config",
    "deepseek_v41_kv_round_policy",
    "install_deepseek_v41_vllm_config",
    "register_deepseek_v41_v2_sampler_config",
    "resolve_deepseek_v41_vllm_spec",
    "validate_deepseek_v41_contract",
]
