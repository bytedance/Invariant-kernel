# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL / vLLM runtime compatibility seams for DeepSeek-V4.1-Flash.

Provides:
1. **Sleep-preservation & frozen-parameter predicates** protecting frozen 32L ViT
   (``vision.*``) and frozen 188.83 GiB ``1x32`` UE8M0 FP8 Engram tables
   (``*.engram.embed.{weight,scale}``) across ``sleep(level=2)`` and
   ``export_trainable_only=True`` refit while keeping trainable ``aligner.*``,
   ``image_{start,end,newline}``, and ``*.engram.{wkv,q_weight,k_weight}`` unfrozen.
2. **Fail-closed rollout topology & ``load_format`` guard** enforcing
   ``rollout.tensor_model_parallel_size == rollout.expert_parallel_size`` (in
   ``{1, 2, 4, 8}``), propagating ``_deepseek_v41_rollout_{tp,ep}_tree_leaves``
   into ``actor_rollout_ref.model.override_config``, and rejecting ``load_format='dummy'``
   when frozen Engram/ViT weights are skipped during trainable-only refit.
3. **``<｜deepseek_image｜>`` (``129264``) ``TokensPrompt`` dedup / collapse**
   eliminating double-expansion when VeRL passes pre-expanded image token spans
   into vLLM multimodal requests.
4. **VeRL ``hf_tokenizer`` / ``hf_processor`` allowlist & ``DeepseekV41VerlProcessor``**
   wrapping ``integrations/transformers/deepseek_v41/vision_render.py`` so DeepSeek-V4.1
   checkpoints (which ship ``tokenizer.json`` + ``encoding/`` without a HF
   ``preprocessor_config.json``) resolve a live multimodal processor and exact
   ``bos=0 / eos=1 / pad=2`` special tokens.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
import json
import os
from pathlib import Path
import sys
from types import MethodType
from typing import Any

from invariant_kernel.integrations.verl.sleep_preserve import (
    merge_preserve_patterns,
    vllm_supports_sleep_preserve_parameter_names,
)
from invariant_kernel.kernels.deepseek_v41.spec import (
    DEEPSEEK_V41_FLASH_SPEC,
    is_deepseek_v41_config,
)

DEEPSEEK_V41_IMAGE_TOKEN: str = "<｜deepseek_image｜>"
DEEPSEEK_V41_IMAGE_TOKEN_ID: int = DEEPSEEK_V41_FLASH_SPEC.image_token_id  # 129264
DEEPSEEK_V41_BOS_TOKEN: str = "<｜begin▁of▁sentence｜>"
DEEPSEEK_V41_EOS_TOKEN: str = "<｜end▁of▁sentence｜>"
DEEPSEEK_V41_PAD_TOKEN: str = "<｜▁pad▁｜>"
DEEPSEEK_V41_PAD_TOKEN_ID: int = 2

DEEPSEEK_V41_ATTN_SPLITTING_OP: str = "vllm::deepseek_v41_invariant_attention"
DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP: str = "vllm::deepseek_v41_invariant_engram_hash"
DEEPSEEK_V41_SPLITTING_OPS: tuple[str, ...] = (
    "vllm::unified_kv_cache_update",
    "vllm::unified_mla_kv_cache_update",
    DEEPSEEK_V41_ATTN_SPLITTING_OP,
    DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP,
)

DEEPSEEK_V41_SLEEP_PRESERVE_VISION_PATTERNS: tuple[str, ...] = ("vision.*",)
DEEPSEEK_V41_SLEEP_PRESERVE_ENGRAM_PATTERNS: tuple[str, ...] = (
    "*.engram.embed.weight",
    "*.engram.embed.scale",
)
DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS: tuple[str, ...] = (
    *DEEPSEEK_V41_SLEEP_PRESERVE_VISION_PATTERNS,
    *DEEPSEEK_V41_SLEEP_PRESERVE_ENGRAM_PATTERNS,
)

DEEPSEEK_V41_SUPPORTED_ROLLOUT_TP_EP: tuple[int, ...] = (1, 2, 4, 8)
_DISALLOWED_DUMMY_LOAD_FORMATS: frozenset[str] = frozenset(
    {"dummy", "dummy_dtensor", "dummy_hf"}
)


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        val = obj.get(key, default)
    elif hasattr(obj, "get"):
        val = obj.get(key, default)
    else:
        val = getattr(obj, key, default)
    return default if val is None else val


def _extract_text_cfg(hf_config: Any) -> Any:
    if hf_config is None:
        return None
    if hasattr(hf_config, "get_text_config"):
        try:
            return hf_config.get_text_config()
        except Exception:
            pass
    tcfg = _cfg_get(hf_config, "text_config")
    return tcfg if tcfg is not None else hf_config


def is_deepseek_v41_frozen_param_name(name: str) -> bool:
    """Return True for DeepSeek-V4.1 weights frozen outside FSDP2/AdamW and skipped on refit.

    Frozen weights:
    - 32-layer ViT backbone: ``vision.*`` / ``model.vision.*`` / ``vision_tower.*``
      (explicitly EXCLUDES trainable ``aligner.*``, ``image_start``, ``image_end``, ``image_newline``).
    - 188.83 GiB ``1x32`` UE8M0 FP8 Engram tables: ``*.engram.embed.*`` / ``engram.embed.*``
      (explicitly EXCLUDES trainable ``*.engram.{wkv,q_weight,k_weight}``).
    """
    cleaned = str(name)
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    if ".engram.embed." in cleaned or cleaned.startswith("engram.embed."):
        return True
    parts = cleaned.split(".")
    if not parts:
        return False
    if parts[0] in ("vision", "vision_tower"):
        return True
    if len(parts) >= 2 and parts[0] == "model" and parts[1] in ("vision", "vision_tower"):
        return True
    return False


def deepseek_v41_sleep_preserve_patterns(
    hf_config: Any,
    engine_kwargs: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return frozen ViT & Engram parameter patterns preserved across vLLM ``sleep(level=2)``.

    Trainable ``aligner.*``, ``image_{start,end,newline}``, and
    ``*.engram.{wkv,q_weight,k_weight}`` are never listed here so every RL weight
    publication refreshes them.
    """
    kwargs = engine_kwargs or {}
    patterns: list[str] = []

    vision_cfg = _cfg_get(hf_config, "vision_config")
    if vision_cfg is not None:
        raw_v_layers = _cfg_get(vision_cfg, "num_hidden_layers")
        if raw_v_layers is None:
            raw_v_layers = _cfg_get(vision_cfg, "n_layers")
        vision_n_layers = (
            int(DEEPSEEK_V41_FLASH_SPEC.vision_layers)
            if raw_v_layers is None
            else int(raw_v_layers)
        )
    else:
        raw_v_layers = _cfg_get(hf_config, "vision_layers")
        if raw_v_layers is None:
            raw_v_layers = _cfg_get(hf_config, "vision_n_layers")
        vision_n_layers = int(raw_v_layers) if raw_v_layers is not None else 0
    if vision_n_layers > 0 and not bool(kwargs.get("language_model_only", False)):
        patterns.extend(DEEPSEEK_V41_SLEEP_PRESERVE_VISION_PATTERNS)

    text_cfg = _extract_text_cfg(hf_config)
    engram_layers = _cfg_get(text_cfg, "engram_layer_ids")
    if engram_layers is None and is_deepseek_v41_config(hf_config):
        engram_layers = DEEPSEEK_V41_FLASH_SPEC.engram_layer_ids
    if engram_layers:
        patterns.extend(DEEPSEEK_V41_SLEEP_PRESERVE_ENGRAM_PATTERNS)

    return merge_preserve_patterns(None, patterns)


def _set_nested_config_value(container: Any, key: str, value: Any) -> None:
    try:
        from omegaconf import DictConfig, open_dict

        if isinstance(container, DictConfig):
            with open_dict(container):
                container[key] = value
            return
    except Exception:
        pass
    if isinstance(container, dict):
        container[key] = value
    else:
        setattr(container, key, value)


def validate_and_propagate_deepseek_v41_rollout_config(config: Any) -> dict[str, Any]:
    """Enforce DeepSeek-V4.1 RL rollout invariants and propagate TP/EP tree leaves.

    Enforces fail-closed:
    1. When ``rollout_tp > 1`` or ``rollout_ep > 1``, ``rollout_ep == rollout_tp``
       and both belong to ``(1, 2, 4, 8)`` so Indexer 8-leaf binary-tree and MoE
       ``K=6`` EP-tree replay match ``0-ULP`` between rollout and training.
    2. Propagates ``_deepseek_v41_rollout_tp_tree_leaves`` and
       ``_deepseek_v41_rollout_ep_tree_leaves`` into
       ``actor_rollout_ref.model.override_config``.
    3. Rejects ``rollout.load_format in {'dummy', 'dummy_dtensor', 'dummy_hf'}``
       because ``export_trainable_only=True`` skips frozen 188.83 GiB FP8 Engram
       tables and frozen 32L ViT (rollout MUST load them directly via
       ``load_format='auto'`` and preserve them across ``sleep(level=2)``).
    4. Merges ``DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS`` into
       ``rollout.engine_kwargs.vllm.sleep_preserve_parameter_names`` when
       supported by installed vLLM.
    """
    actor_ref = _cfg_get(config, "actor_rollout_ref")
    rollout_cfg = _cfg_get(actor_ref, "rollout")
    model_cfg = _cfg_get(actor_ref, "model")

    rollout_tp = int(_cfg_get(rollout_cfg, "tensor_model_parallel_size", 1) or 1)
    rollout_ep = int(_cfg_get(rollout_cfg, "expert_parallel_size", 1) or 1)

    if rollout_tp > 1 or rollout_ep > 1:
        if rollout_ep != rollout_tp:
            raise RuntimeError(
                "DeepSeek-V4.1 0-ULP RL with rollout tensor_model_parallel_size > 1 or "
                "expert_parallel_size > 1 requires matching "
                "rollout.expert_parallel_size == rollout.tensor_model_parallel_size "
                f"(got tp={rollout_tp}, ep={rollout_ep}) so Two-Level Indexer "
                "binary-tree scoring and MoE K=6 EP-tree combine replay bit-identically."
            )
        if rollout_tp not in DEEPSEEK_V41_SUPPORTED_ROLLOUT_TP_EP:
            raise RuntimeError(
                "DeepSeek-V4.1 0-ULP RL rollout tensor_model_parallel_size/expert_parallel_size "
                f"must be in {DEEPSEEK_V41_SUPPORTED_ROLLOUT_TP_EP}, got tp={rollout_tp}, ep={rollout_ep}."
            )
        if model_cfg is not None:
            override_cfg = _cfg_get(model_cfg, "override_config")
            if override_cfg is None:
                _set_nested_config_value(model_cfg, "override_config", {})
                override_cfg = _cfg_get(model_cfg, "override_config")
            _set_nested_config_value(override_cfg, "_deepseek_v41_rollout_tp_tree_leaves", rollout_tp)
            _set_nested_config_value(override_cfg, "_deepseek_v41_rollout_ep_tree_leaves", rollout_ep)

    load_format = str(_cfg_get(rollout_cfg, "load_format", "auto") or "auto").strip().lower()
    if load_format in _DISALLOWED_DUMMY_LOAD_FORMATS:
        raise RuntimeError(
            "DeepSeek-V4.1 RL requires rollout.load_format='auto' (or 'safetensors'), "
            f"not {load_format!r}: frozen 188.83 GiB FP8 Engram tables (*.engram.embed.*) "
            "and frozen 32L ViT (vision.*) are excluded from export_trainable_only=True refit "
            "and must load directly from checkpoint and persist across sleep(level=2)."
        )

    applied_preserve: list[str] = []
    if rollout_cfg is not None and vllm_supports_sleep_preserve_parameter_names():
        engine_kwargs = _cfg_get(rollout_cfg, "engine_kwargs")
        vllm_kwargs = _cfg_get(engine_kwargs, "vllm") if engine_kwargs is not None else None
        if vllm_kwargs is not None:
            existing = _cfg_get(vllm_kwargs, "sleep_preserve_parameter_names")
            merged = merge_preserve_patterns(existing, DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS)
            _set_nested_config_value(vllm_kwargs, "sleep_preserve_parameter_names", merged)
            applied_preserve = merged

    return {
        "rollout_tp": rollout_tp,
        "rollout_ep": rollout_ep,
        "load_format": load_format,
        "sleep_preserve_patterns": applied_preserve,
    }


# ---------------------------------------------------------------------------
# <｜deepseek_image｜> (129264) TokensPrompt Dedup / Collapse & Expansion
# ---------------------------------------------------------------------------


def _partition_image_token_runs(
    prompt_token_ids: Sequence[int],
    expected_span_lengths: Sequence[int],
    *,
    image_token_id: int = DEEPSEEK_V41_IMAGE_TOKEN_ID,
) -> list[tuple[int, int, int]]:
    """Map contiguous ``image_token_id`` runs to ``(run_start, run_len, num_images)`` triples.

    Accepts unexpanded placeholders (1 token/image), pre-expanded spans
    (``L_i`` tokens/image), adjacent back-to-back images, and mixed prompts;
    fails closed with ``ValueError`` on any image count or length mismatch.
    """
    n_imgs = len(expected_span_lengths)
    for idx, span_len in enumerate(expected_span_lengths):
        if int(span_len) <= 0:
            raise ValueError(
                f"expected_span_lengths[{idx}] must be positive, got {span_len}"
            )

    runs: list[tuple[int, int]] = []
    i = 0
    n_tok = len(prompt_token_ids)
    while i < n_tok:
        if int(prompt_token_ids[i]) == int(image_token_id):
            j = i + 1
            while j < n_tok and int(prompt_token_ids[j]) == int(image_token_id):
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1

    if n_imgs == 0:
        if runs:
            raise ValueError(
                f"Found {len(runs)} <｜deepseek_image｜> placeholder run(s) "
                "but expected_span_lengths is empty"
            )
        return []

    if not runs:
        raise ValueError(
            f"Expected {n_imgs} image placeholder(s) (token_id={image_token_id}), found 0"
        )
    if len(runs) > n_imgs:
        raise ValueError(
            f"Found {len(runs)} separate image token runs for only {n_imgs} image(s)"
        )

    # Exact backtracking/memoized partition assigning each run c >= 1 consecutive images
    # where each image contributes either 1 (unexpanded) or expected_span_lengths[img_i] (pre-expanded).
    n_runs = len(runs)

    def _run_matches(run_len: int, start_img: int, count: int) -> bool:
        if count == 1:
            return run_len == 1 or run_len == int(expected_span_lengths[start_img])
        # Fast paths: all pre-expanded or all unexpanded
        if run_len == count:
            return True
        if sum(int(expected_span_lengths[k]) for k in range(start_img, start_img + count)) == run_len:
            return True
        # General mixed subset-sum over {1, L_k}
        reachable = {0}
        for k in range(start_img, start_img + count):
            lk = int(expected_span_lengths[k])
            nxt = set()
            for s in reachable:
                if s + 1 <= run_len:
                    nxt.add(s + 1)
                if s + lk <= run_len:
                    nxt.add(s + lk)
            reachable = nxt
            if not reachable:
                return False
        return run_len in reachable

    memo: dict[tuple[int, int], list[int] | None] = {}

    def _solve(r_idx: int, img_idx: int) -> list[int] | None:
        key = (r_idx, img_idx)
        if key in memo:
            return memo[key]
        if r_idx == n_runs:
            res = [] if img_idx == n_imgs else None
            memo[key] = res
            return res
        rem_runs = n_runs - r_idx - 1
        max_c = (n_imgs - img_idx) - rem_runs
        _, run_len = runs[r_idx]
        # Prefer c=1 (one run per image) first when valid, then larger c for back-to-back images.
        for c in range(1, max_c + 1):
            if _run_matches(run_len, img_idx, c):
                tail = _solve(r_idx + 1, img_idx + c)
                if tail is not None:
                    res = [c, *tail]
                    memo[key] = res
                    return res
        memo[key] = None
        return None

    counts = _solve(0, 0)
    if counts is None:
        raise ValueError(
            f"Cannot align <｜deepseek_image｜> token runs {runs} with "
            f"expected_span_lengths={list(expected_span_lengths)}"
        )
    return [(runs[r][0], runs[r][1], counts[r]) for r in range(n_runs)]


def collapse_deepseek_v41_image_tokens(
    prompt_token_ids: Sequence[int],
    expected_span_lengths: Sequence[int] | None = None,
    *,
    image_token_id: int = DEEPSEEK_V41_IMAGE_TOKEN_ID,
) -> list[int]:
    """Collapse pre-expanded ``<｜deepseek_image｜>`` spans to 1 placeholder per image.

    Prevents vLLM's multimodal processor from multiplying pre-expanded VeRL
    ``TokensPrompt`` spans (``[129264] * L_i`` -> ``L_i * L_i``). When
    ``expected_span_lengths`` is provided, uses exact DP run partitioning (handling
    back-to-back images and failing closed on mismatched counts/spans). When
    ``expected_span_lengths`` is ``None`` (e.g. VeRL ``dedup_image_tokens``),
    collapses every contiguous run of ``image_token_id`` to a single placeholder.
    """
    if expected_span_lengths is None:
        img_id = int(image_token_id)
        out_dedup: list[int] = []
        prev_is_img = False
        for raw_tok in prompt_token_ids:
            tok_i = int(raw_tok)
            if tok_i == img_id:
                if not prev_is_img:
                    out_dedup.append(tok_i)
                prev_is_img = True
            else:
                out_dedup.append(tok_i)
                prev_is_img = False
        return out_dedup

    partition = _partition_image_token_runs(
        prompt_token_ids, expected_span_lengths, image_token_id=image_token_id
    )
    if not partition:
        return [int(t) for t in prompt_token_ids]

    out: list[int] = []
    cursor = 0
    for run_start, run_len, num_imgs in partition:
        out.extend(int(t) for t in prompt_token_ids[cursor:run_start])
        out.extend([int(image_token_id)] * num_imgs)
        cursor = run_start + run_len
    out.extend(int(t) for t in prompt_token_ids[cursor:])
    return out


def normalize_deepseek_v41_expanded_image_tokens(
    prompt_token_ids: Sequence[int],
    expected_span_lengths: Sequence[int],
    *,
    image_token_id: int = DEEPSEEK_V41_IMAGE_TOKEN_ID,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Idempotently normalize unexpanded or pre-expanded prompts to exact ``L_i`` spans.

    Returns ``(expanded_token_ids, image_ranges)`` where ``image_ranges`` is
    ``[(start_0, L_0), (start_1, L_1), ...]`` in ``expanded_token_ids``.
    """
    partition = _partition_image_token_runs(
        prompt_token_ids, expected_span_lengths, image_token_id=image_token_id
    )
    if not partition:
        return [int(t) for t in prompt_token_ids], []

    out: list[int] = []
    ranges: list[tuple[int, int]] = []
    cursor = 0
    img_idx = 0
    for run_start, run_len, num_imgs in partition:
        out.extend(int(t) for t in prompt_token_ids[cursor:run_start])
        for _ in range(num_imgs):
            span_len = int(expected_span_lengths[img_idx])
            ranges.append((len(out), span_len))
            out.extend([int(image_token_id)] * span_len)
            img_idx += 1
        cursor = run_start + run_len
    out.extend(int(t) for t in prompt_token_ids[cursor:])
    return out, ranges


def build_deepseek_v41_image_token_types(
    seq_len: int,
    image_grids: Sequence[tuple[int, int]],
    image_starts: Sequence[int],
) -> list[int]:
    """Build exact per-token ``token_types`` (``TEXT=-1``, ``0..3`` on image spans)."""
    from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
        TOKEN_TYPE_TEXT,
        deepseek_v41_image_token_types,
    )

    if len(image_grids) != len(image_starts):
        raise ValueError(
            f"image_grids ({len(image_grids)}) and image_starts ({len(image_starts)}) length mismatch"
        )
    types = [int(TOKEN_TYPE_TEXT)] * int(seq_len)
    for (n_llm_h, n_llm_w), start in zip(image_grids, image_starts, strict=True):
        span_types = deepseek_v41_image_token_types(int(n_llm_h), int(n_llm_w)).tolist()
        end = int(start) + len(span_types)
        if int(start) < 0 or end > int(seq_len):
            raise ValueError(
                f"Image span [{start}, {end}) out of bounds for seq_len={seq_len}"
            )
        types[int(start) : end] = span_types
    return types


# ---------------------------------------------------------------------------
# DeepseekV41VerlProcessor & VeRL hf_tokenizer / hf_processor Allowlist Hooks
# ---------------------------------------------------------------------------


_DEEPSEEK_V41_PROCESSOR_CLASS_NAMES: frozenset[str] = frozenset(
    {"DeepseekV41VerlProcessor", "DeepseekV41Processor", "DeepseekV41VLProcessor"}
)


def _is_deepseek_v41_processor(processor: Any) -> bool:
    if processor is None:
        return False
    if isinstance(processor, DeepseekV41VerlProcessor):
        return True
    return type(processor).__name__ in _DEEPSEEK_V41_PROCESSOR_CLASS_NAMES


def _resolve_deepseek_v41_thinking_mode(kwargs: Mapping[str, Any]) -> str:
    """Resolve ``thinking_mode`` matching ``chat_template.jinja`` aliases."""
    explicit = kwargs.get("thinking_mode")
    if explicit is not None:
        mode = str(explicit)
        if mode not in ("chat", "thinking"):
            raise ValueError(f"Invalid thinking_mode {mode!r}; expected 'chat' or 'thinking'")
        return mode
    if kwargs.get("thinking") is not None:
        return "thinking" if bool(kwargs["thinking"]) else "chat"
    if kwargs.get("enable_thinking") is not None:
        return "thinking" if bool(kwargs["enable_thinking"]) else "chat"
    effort = kwargs.get("reasoning_effort")
    if isinstance(effort, str) and effort == "none":
        return "chat"
    return "thinking"


def _strip_trailing_generation_prompt(prompt: Any, messages: Sequence[Mapping[str, Any]]) -> Any:
    """Strip trailing ``<｜Assistant｜><think>`` / ``</think>`` when ``add_generation_prompt=False``."""
    from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
        DEEPSEEK_V41_ASSISTANT_TOKEN,
        DEEPSEEK_V41_THINKING_END_TOKEN,
        DEEPSEEK_V41_THINKING_START_TOKEN,
        DeepseekV41Prompt,
    )

    if not messages:
        return prompt
    last_role = str(messages[-1].get("role", ""))
    if last_role == "assistant":
        return prompt
    text = str(prompt)
    for suffix in (
        DEEPSEEK_V41_ASSISTANT_TOKEN + DEEPSEEK_V41_THINKING_START_TOKEN,
        DEEPSEEK_V41_ASSISTANT_TOKEN + DEEPSEEK_V41_THINKING_END_TOKEN,
    ):
        if text.endswith(suffix):
            new_len = len(text) - len(suffix)
            if isinstance(prompt, DeepseekV41Prompt):
                kept_spans = tuple((s, e) for s, e in prompt.special_spans if e <= new_len)
                return DeepseekV41Prompt(text[:new_len], kept_spans)
            return text[:new_len]
    return prompt


def _wrap_batch_feature(payload: dict[str, Any]) -> Any:
    """Wrap processor outputs in ``transformers.BatchFeature`` when available."""
    try:
        from transformers.feature_extraction_utils import BatchFeature
    except Exception:
        return payload
    return BatchFeature(data=payload)


def render_deepseek_v41_chat_template(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenize: bool = False,
    add_generation_prompt: bool = True,
    tools: list[dict[str, Any]] | None = None,
    return_dict: bool = False,
    return_tensors: str | None = None,
    **kwargs: Any,
) -> Any:
    """Render DeepSeek-V4.1 messages via exact ``encode_deepseek_v41_messages`` semantics.

    Handles both text-only and multimodal OpenAI-style conversations, supports
    ``thinking_mode`` / ``enable_thinking`` / ``thinking`` / ``reasoning_effort``
    / ``drop_thinking`` / ``tools`` / ``add_generation_prompt=False``, and returns
    either a literal-safe :class:`DeepseekV41Prompt` (``str`` subclass), token IDs,
    or a ``BatchFeature`` dict when ``return_dict=True``.
    """
    from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
        encode_deepseek_v41_messages,
        tokenize_deepseek_v41_prompt,
    )

    thinking_mode = _resolve_deepseek_v41_thinking_mode(kwargs)
    effort_raw = kwargs.get("reasoning_effort")
    if isinstance(effort_raw, str) and effort_raw in {"none", "minimal", "medium", "xhigh"}:
        effort_map = {"none": 75, "minimal": 50, "medium": 75, "xhigh": 75}
        effort_val: str | int | None = effort_map[effort_raw]
    else:
        effort_val = effort_raw
    drop_thinking = bool(kwargs.get("drop_thinking", True))
    add_bos = bool(kwargs.get("add_default_bos_token", True))

    prompt, _ordered_images, _spans = encode_deepseek_v41_messages(
        [dict(m) for m in messages],
        thinking_mode=thinking_mode,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_bos,
        reasoning_effort=effort_val,
        tools=tools,
    )
    if not add_generation_prompt:
        prompt = _strip_trailing_generation_prompt(prompt, messages)
    if not tokenize:
        return prompt

    if hasattr(tokenizer, "backend_tokenizer"):
        token_ids = tokenize_deepseek_v41_prompt(prompt, tokenizer)
    else:
        token_ids = list(tokenizer.encode(str(prompt), add_special_tokens=False))

    if return_dict:
        if return_tensors == "pt":
            import torch

            out: dict[str, Any] = {
                "input_ids": torch.tensor([token_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
            }
        else:
            out = {
                "input_ids": token_ids,
                "attention_mask": [1] * len(token_ids),
            }
        return _wrap_batch_feature(out)

    if return_tensors == "pt":
        import torch

        return torch.tensor([token_ids], dtype=torch.long)
    return token_ids


def _load_deepseek_v41_chat_template_text(name_or_path: str | Path | None) -> str | None:
    if name_or_path is None:
        return None
    jinja_path = Path(str(name_or_path)) / "chat_template.jinja"
    if not jinja_path.is_file():
        return None
    try:
        return jinja_path.read_text(encoding="utf-8")
    except Exception:
        return None


def _bind_deepseek_v41_tokenizer_chat_template(
    tokenizer: Any,
    *,
    name_or_path: str | Path | None = None,
) -> None:
    """Ensure DeepSeek-V4.1 tokenizers never raise ``chat_template is not set`` in VeRL."""
    if getattr(tokenizer, "chat_template", None) is None:
        jinja_text = _load_deepseek_v41_chat_template_text(name_or_path)
        if jinja_text is None:
            tok_src = getattr(tokenizer, "name_or_path", None)
            if tok_src:
                jinja_text = _load_deepseek_v41_chat_template_text(tok_src)
        if jinja_text is not None:
            try:
                tokenizer.chat_template = jinja_text
            except Exception:
                pass

    if getattr(tokenizer, "chat_template", None) is None and not getattr(
        tokenizer, "_deepseek_v41_apply_chat_template_bound", False
    ):
        def _bound_apply_chat_template(
            tok_self: Any,
            conversation: Sequence[Mapping[str, Any]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            tools: list[dict[str, Any]] | None = None,
            return_dict: bool = False,
            return_tensors: str | None = None,
            **kwargs: Any,
        ) -> Any:
            return render_deepseek_v41_chat_template(
                tok_self,
                conversation,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                return_dict=return_dict,
                return_tensors=return_tensors,
                **kwargs,
            )

        try:
            tokenizer.apply_chat_template = MethodType(_bound_apply_chat_template, tokenizer)
            tokenizer._deepseek_v41_apply_chat_template_bound = True
        except Exception:
            pass


def normalize_deepseek_v41_tokenizer_special_tokens(
    tokenizer: Any,
    *,
    config: Any = None,
    name_or_path: str | Path | None = None,
) -> Any:
    """Ensure DeepSeek-V4.1 tokenizers carry canonical ``bos=0, eos=1, pad=2`` & chat template."""
    if tokenizer is None:
        return None
    is_target = is_deepseek_v41_config(config)
    if not is_target and name_or_path is not None:
        cfg_file = Path(str(name_or_path)) / "config.json"
        if cfg_file.is_file():
            try:
                is_target = is_deepseek_v41_config(json.loads(cfg_file.read_text(encoding="utf-8")))
            except Exception:
                is_target = False
    if not is_target:
        return tokenizer

    if getattr(tokenizer, "bos_token", None) is None:
        tokenizer.bos_token = DEEPSEEK_V41_BOS_TOKEN
    if getattr(tokenizer, "eos_token", None) is None:
        tokenizer.eos_token = DEEPSEEK_V41_EOS_TOKEN
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if getattr(tokenizer, "pad_token", None) is None or pad_id is None or pad_id == eos_id:
        converted = None
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            converted = tokenizer.convert_tokens_to_ids(DEEPSEEK_V41_PAD_TOKEN)
        if converted is not None and int(converted) == DEEPSEEK_V41_PAD_TOKEN_ID:
            tokenizer.pad_token = DEEPSEEK_V41_PAD_TOKEN
    _bind_deepseek_v41_tokenizer_chat_template(tokenizer, name_or_path=name_or_path)
    return tokenizer


@dataclass(frozen=True)
class _DeepseekV41ImageProcessorProxy:
    """Lightweight image-processor metadata exposed for VeRL VL Continuous Token detection."""

    patch_size: int = DEEPSEEK_V41_FLASH_SPEC.patch_size
    downsample_ratio: int = DEEPSEEK_V41_FLASH_SPEC.downsample_ratio
    max_image_tokens: int = DEEPSEEK_V41_FLASH_SPEC.vision_max_n_token
    min_pixels: int = DEEPSEEK_V41_FLASH_SPEC.vision_min_pixels
    max_wh_ratio: float | None = None


class DeepseekV41VerlProcessor:
    """Lightweight VeRL multimodal processor adapter for DeepSeek-V4.1-Flash checkpoints.

    Reuses ``integrations/transformers/deepseek_v41/vision_render.py`` so pixel preprocessing, grid planning,
    ``<｜deepseek_image｜>`` (``129264``) span expansion, ``token_types`` (``-1 / 0..3``),
    and ``image_mask`` match official ``inference/image_processor.py`` bit-for-bit.
    """

    image_token: str = DEEPSEEK_V41_IMAGE_TOKEN
    image_token_id: int = DEEPSEEK_V41_IMAGE_TOKEN_ID

    def __init__(
        self,
        tokenizer: Any,
        config: Any = None,
        *,
        name_or_path: str | Path | None = None,
    ) -> None:
        self.tokenizer = normalize_deepseek_v41_tokenizer_special_tokens(
            tokenizer, config=config, name_or_path=name_or_path
        )
        self.config = config
        resolved_img_id = DEEPSEEK_V41_IMAGE_TOKEN_ID
        if self.tokenizer is not None and hasattr(self.tokenizer, "convert_tokens_to_ids"):
            try:
                raw_img_id = self.tokenizer.convert_tokens_to_ids(self.image_token)
                unk_id = getattr(self.tokenizer, "unk_token_id", None)
                if raw_img_id is not None and int(raw_img_id) >= 0 and raw_img_id != unk_id:
                    resolved_img_id = int(raw_img_id)
            except Exception:
                pass
        self.image_token_id = resolved_img_id
        vision_cfg = _cfg_get(config, "vision_config")
        self.patch_size = int(
            _cfg_get(vision_cfg, "patch_size", DEEPSEEK_V41_FLASH_SPEC.patch_size)
            or DEEPSEEK_V41_FLASH_SPEC.patch_size
        )
        self.downsample_ratio = int(
            _cfg_get(vision_cfg, "downsample_ratio", DEEPSEEK_V41_FLASH_SPEC.downsample_ratio)
            or DEEPSEEK_V41_FLASH_SPEC.downsample_ratio
        )
        self.max_image_tokens = int(
            _cfg_get(vision_cfg, "max_image_tokens", DEEPSEEK_V41_FLASH_SPEC.vision_max_n_token)
            or DEEPSEEK_V41_FLASH_SPEC.vision_max_n_token
        )
        self.min_pixels = int(
            _cfg_get(vision_cfg, "min_pixels", DEEPSEEK_V41_FLASH_SPEC.vision_min_pixels)
            or DEEPSEEK_V41_FLASH_SPEC.vision_min_pixels
        )
        self.max_wh_ratio = _cfg_get(vision_cfg, "max_wh_ratio", None)
        # Expose ``image_processor`` so VeRL's ``_is_multimodal_processor`` selects
        # ``VLContinuousTokenBuilder`` (``supports_multimodal() == True``) and reads
        # ``patch_size=14`` in ``AgentLoopBase.process_multi_modal_info``.
        self.image_processor = _DeepseekV41ImageProcessorProxy(
            patch_size=self.patch_size,
            downsample_ratio=self.downsample_ratio,
            max_image_tokens=self.max_image_tokens,
            min_pixels=self.min_pixels,
            max_wh_ratio=self.max_wh_ratio,
        )

    @property
    def chat_template(self) -> str | None:
        return getattr(self.tokenizer, "chat_template", None)

    def decode(self, *args: Any, **kwargs: Any) -> Any:
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args: Any, **kwargs: Any) -> Any:
        return self.tokenizer.batch_decode(*args, **kwargs)

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
        return_dict: bool = False,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> Any:
        return render_deepseek_v41_chat_template(
            self.tokenizer,
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            return_dict=return_dict,
            return_tensors=return_tensors,
            **kwargs,
        )

    def __call__(
        self,
        text: str | Sequence[str] | None = None,
        images: Any = None,
        *,
        return_tensors: str | None = "pt",
        **kwargs: Any,
    ) -> Any:
        del kwargs
        import torch

        from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
            DeepseekV41Prompt,
            num_deepseek_v41_image_tokens,
            preprocess_deepseek_v41_image,
            tokenize_deepseek_v41_prompt,
        )

        if text is None:
            texts: list[Any] = [""]
        elif isinstance(text, str):
            texts = [text]
        else:
            texts = list(text)

        flat_images: list[Any] = []
        if images is not None:
            if isinstance(images, (list, tuple)):
                for item in images:
                    if isinstance(item, (list, tuple)):
                        flat_images.extend(item)
                    elif item is not None:
                        flat_images.append(item)
            else:
                flat_images.append(images)

        patch_chunks: list[torch.Tensor] = []
        vit_grids: list[list[int]] = []
        llm_grids: list[tuple[int, int]] = []
        span_lens: list[int] = []
        for img in flat_images:
            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w, _types = preprocess_deepseek_v41_image(
                img,
                patch_size=self.patch_size,
                downsample_ratio=self.downsample_ratio,
                max_image_tokens=self.max_image_tokens,
                min_pixels=self.min_pixels,
                max_wh_ratio=self.max_wh_ratio,
            )
            patch_chunks.append(patches)
            vit_grids.append([1, int(n_vit_h), int(n_vit_w)])
            llm_grids.append((int(n_llm_h), int(n_llm_w)))
            span_lens.append(int(num_deepseek_v41_image_tokens(n_llm_h, n_llm_w)))

        if len(texts) != 1 and flat_images:
            raise ValueError(
                "DeepseekV41VerlProcessor multimodal call expects a single text prompt per batch item"
            )

        encoded_rows: list[list[int]] = []
        token_type_rows: list[list[int]] = []
        # Only emit sequence-length token_types/image_mask when actual image inputs are
        # present; text-only calls (e.g. DAPO) must not materialize variable-length
        # multimodal tensors that crash extract_multi_modal_inputs across samples.
        emit_token_types = bool(patch_chunks)
        for row_idx, prompt_item in enumerate(texts):
            if isinstance(prompt_item, DeepseekV41Prompt) and hasattr(
                self.tokenizer, "backend_tokenizer"
            ):
                raw_ids = tokenize_deepseek_v41_prompt(prompt_item, self.tokenizer)
            else:
                raw_ids = list(self.tokenizer.encode(str(prompt_item), add_special_tokens=False))
            if row_idx == 0 and span_lens:
                if self.image_token_id not in raw_ids:
                    # Placeholder-stripped text (e.g. skip_special_tokens=True): still
                    # materialize pixel_values & image_grid_thw without emitting misaligned
                    # token_types / image_mask.
                    encoded_rows.append(raw_ids)
                    token_type_rows.append([-1] * len(raw_ids))
                    emit_token_types = False
                else:
                    exp_ids, ranges = normalize_deepseek_v41_expanded_image_tokens(
                        raw_ids, span_lens, image_token_id=self.image_token_id
                    )
                    ttypes = build_deepseek_v41_image_token_types(
                        len(exp_ids), llm_grids, [r[0] for r in ranges]
                    )
                    encoded_rows.append(exp_ids)
                    token_type_rows.append(ttypes)
            else:
                encoded_rows.append(raw_ids)
                token_type_rows.append([-1] * len(raw_ids))

        max_len = max((len(r) for r in encoded_rows), default=0)
        raw_pad = getattr(self.tokenizer, "pad_token_id", None)
        pad_id = DEEPSEEK_V41_PAD_TOKEN_ID if raw_pad is None else int(raw_pad)
        padded_ids = [r + [pad_id] * (max_len - len(r)) for r in encoded_rows]
        attn_masks = [[1] * len(r) + [0] * (max_len - len(r)) for r in encoded_rows]

        out: dict[str, Any] = {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long) if return_tensors == "pt" else padded_ids,
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long) if return_tensors == "pt" else attn_masks,
        }
        if emit_token_types:
            padded_ttypes = [t + [-1] * (max_len - len(t)) for t in token_type_rows]
            out["token_types"] = (
                torch.tensor(padded_ttypes, dtype=torch.long)
                if return_tensors == "pt"
                else padded_ttypes
            )
            if return_tensors == "pt":
                out["image_mask"] = out["token_types"] >= 0
            else:
                out["image_mask"] = [[v >= 0 for v in row] for row in padded_ttypes]

        if patch_chunks:
            out["pixel_values"] = torch.cat(patch_chunks, dim=0)
            out["image_grid_thw"] = torch.tensor(vit_grids, dtype=torch.long)
        return _wrap_batch_feature(out)


def _read_checkpoint_config_dict(name_or_path: Any) -> dict[str, Any] | None:
    if name_or_path is None:
        return None
    cfg_path = Path(str(name_or_path)) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def patch_verl_deepseek_v41_hf_tokenizer() -> bool:
    """Wrap ``verl.utils.tokenizer.tokenizer.hf_tokenizer`` for DeepSeek-V4.1 ``bos/eos/pad``."""
    try:
        import verl.utils  # noqa: F401
        import verl.utils.tokenizer  # noqa: F401
        import verl.utils.tokenizer.tokenizer as verl_tok_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return False
    try:
        import verl.workers.config.model  # noqa: F401
    except Exception:
        pass

    current = getattr(verl_tok_mod, "hf_tokenizer", None)
    if current is None:
        return False
    if getattr(current, "_deepseek_v41_hf_tokenizer_patched", False):
        patched = current
    else:
        original_hf_tokenizer = current

        @wraps(original_hf_tokenizer)
        def _wrapped_hf_tokenizer(name_or_path, *args, **kwargs):
            cfg_dict = _read_checkpoint_config_dict(name_or_path)
            if is_deepseek_v41_config(cfg_dict):
                from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
                    load_deepseek_v41_tokenizer,
                )

                tok = load_deepseek_v41_tokenizer(name_or_path)
                return normalize_deepseek_v41_tokenizer_special_tokens(
                    tok, config=cfg_dict, name_or_path=name_or_path
                )
            tok = original_hf_tokenizer(name_or_path, *args, **kwargs)
            return normalize_deepseek_v41_tokenizer_special_tokens(tok, name_or_path=name_or_path)

        _wrapped_hf_tokenizer._deepseek_v41_hf_tokenizer_patched = True
        _wrapped_hf_tokenizer._original_hf_tokenizer = original_hf_tokenizer
        verl_tok_mod.hf_tokenizer = _wrapped_hf_tokenizer
        patched = _wrapped_hf_tokenizer

    for mod_name in (
        "verl.utils.tokenizer",
        "verl.utils",
        "verl.workers.config.model",
        "verl.trainer.main_ppo",
        "verl.trainer.main_generation",
        "verl.model_merger.base_model_merger",
        "verl.model_merger.megatron_model_merger",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "hf_tokenizer"):
            reexport_mod.hf_tokenizer = patched
    return True


def patch_verl_deepseek_v41_hf_processor() -> bool:
    """Wrap ``verl.utils.tokenizer.tokenizer.hf_processor`` to accept DeepSeek-V4.1.

    Upstream VeRL's ``hf_processor`` matches a fixed allowlist of HF processor class names
    and falls back to ``None`` for DeepSeek-V4.1 checkpoints (which ship ``tokenizer.json``
    + ``encoding/`` without ``preprocessor_config.json``). For ``is_deepseek_v41_config``
    checkpoints this returns either an installed ``DeepseekV41*Processor`` or our exact
    :class:`DeepseekV41VerlProcessor`.
    """
    try:
        import verl.utils  # noqa: F401
        import verl.utils.tokenizer  # noqa: F401
        import verl.utils.tokenizer.tokenizer as verl_tok_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return False
    try:
        import verl.workers.config.model  # noqa: F401
    except Exception:
        pass

    current = getattr(verl_tok_mod, "hf_processor", None)
    if current is None:
        return False
    if getattr(current, "_deepseek_v41_hf_processor_patched", False):
        patched = current
    else:
        original_hf_processor = current

        @wraps(original_hf_processor)
        def _wrapped_hf_processor(name_or_path, **kwargs):
            cfg_dict = _read_checkpoint_config_dict(name_or_path)
            if is_deepseek_v41_config(cfg_dict):
                try:
                    from transformers import AutoProcessor, PreTrainedTokenizerBase

                    candidate = AutoProcessor.from_pretrained(name_or_path, **kwargs)
                    if (
                        not isinstance(candidate, PreTrainedTokenizerBase)
                        and candidate.__class__.__name__
                        in {"DeepseekV41Processor", "DeepseekV41VLProcessor"}
                    ):
                        candidate.config = cfg_dict
                        normalize_deepseek_v41_tokenizer_special_tokens(
                            getattr(candidate, "tokenizer", None),
                            config=cfg_dict,
                            name_or_path=name_or_path,
                        )
                        return candidate
                except Exception:
                    pass
                from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
                    load_deepseek_v41_tokenizer,
                )

                tok = load_deepseek_v41_tokenizer(name_or_path)
                return DeepseekV41VerlProcessor(tok, config=cfg_dict, name_or_path=name_or_path)
            return original_hf_processor(name_or_path, **kwargs)

        _wrapped_hf_processor._deepseek_v41_hf_processor_patched = True
        _wrapped_hf_processor._original_hf_processor = original_hf_processor
        verl_tok_mod.hf_processor = _wrapped_hf_processor
        patched = _wrapped_hf_processor

    for mod_name in (
        "verl.utils.tokenizer",
        "verl.utils",
        "verl.workers.config.model",
        "verl.model_merger.base_model_merger",
        "verl.model_merger.megatron_model_merger",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "hf_processor"):
            reexport_mod.hf_processor = patched
    return True


def _dict_compilation_config(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return json.loads(value)
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    return dict(value)


def build_deepseek_v41_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Build DeepSeek-V4.1 ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` policy."""
    from invariant_kernel.integrations.vllm import compilation as compilation_mod

    policy_fn = getattr(compilation_mod, "deepseek_v41_invariant_compilation_config", None)
    if callable(policy_fn):
        return policy_fn(requested, cudagraph_mode=cudagraph_mode)
    return compilation_mod._build_invariant_compilation_policy(
        requested,
        model_label="DeepSeek-V4.1",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("FULL_AND_PIECEWISE",),
        enforce_mode3=True,
        extra_splitting_ops=DEEPSEEK_V41_SPLITTING_OPS,
    )


def patch_verl_deepseek_v41_dedup_image_tokens() -> bool:
    """Extend VeRL ``dedup_image_tokens`` to collapse DeepSeek-V4.1 ``129264`` placeholder runs.

    Upstream VeRL ``dedup_image_tokens`` only handles ``Qwen*VLProcessor`` and
    ``Gemma4Processor``, leaving pre-expanded ``[129264] * L_i`` spans uncollapsed so
    vLLM's ``DeepseekV4VLMultiModalProcessor`` expands every token by ``L_i`` again
    (``L_i * L_i`` double-expansion crash). Chains cleanly atop existing wrappers.
    """
    try:
        import verl.workers.rollout.utils as rollout_utils
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return False

    current = getattr(rollout_utils, "dedup_image_tokens", None)
    if current is None:
        return False
    if getattr(current, "_deepseek_v41_dedup_patched", False):
        patched = current
    else:
        prev_dedup = current

        @wraps(prev_dedup)
        def _wrapped_dsv41_dedup_image_tokens(prompt_ids, processor):
            if _is_deepseek_v41_processor(processor):
                img_id = int(getattr(processor, "image_token_id", DEEPSEEK_V41_IMAGE_TOKEN_ID))
                return collapse_deepseek_v41_image_tokens(prompt_ids, image_token_id=img_id)
            return prev_dedup(prompt_ids, processor)

        _wrapped_dsv41_dedup_patched = True
        _wrapped_dsv41_dedup_image_tokens._deepseek_v41_dedup_patched = _wrapped_dsv41_dedup_patched
        _wrapped_dsv41_dedup_image_tokens._previous_dedup_image_tokens = prev_dedup
        rollout_utils.dedup_image_tokens = _wrapped_dsv41_dedup_image_tokens
        patched = _wrapped_dsv41_dedup_image_tokens

    for mod_name in (
        "verl.workers.rollout.utils",
        "verl.workers.rollout.vllm_rollout.vllm_async_server",
        "verl.workers.rollout.trtllm_rollout.trtllm_async_server",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "dedup_image_tokens"):
            reexport_mod.dedup_image_tokens = patched
    return True


def _wrap_compute_mm_inputs_on_class(cls: Any) -> bool:
    if cls is None or not hasattr(cls, "_compute_multi_modal_inputs"):
        return False
    current = cls._compute_multi_modal_inputs
    if getattr(current, "_deepseek_v41_mm_inputs_patched", False):
        return True

    @wraps(current)
    def _wrapped_compute_multi_modal_inputs(self, output, input_ids):
        mm_inputs = current(self, output, input_ids)
        if isinstance(mm_inputs, dict) and _is_deepseek_v41_processor(getattr(self, "processor", None)):
            mm_inputs.pop("token_types", None)
            mm_inputs.pop("image_mask", None)
        return mm_inputs

    _wrapped_compute_multi_modal_inputs._deepseek_v41_mm_inputs_patched = True
    _wrapped_compute_multi_modal_inputs._original_compute_multi_modal_inputs = current
    cls._compute_multi_modal_inputs = _wrapped_compute_multi_modal_inputs
    return True


def patch_verl_deepseek_v41_agent_loop_mm_inputs() -> bool:
    """Strip variable-length ``token_types``/``image_mask`` from AgentLoop ``multi_modal_inputs``.

    ``AgentLoopWorker._compute_multi_modal_inputs`` (and its ``@ray.remote``
    ``AgentLoopWorkerTQ`` subclass in VeRL V1 TransferQueue mode) re-runs the
    processor on ``skip_special_tokens=True`` decoded text to obtain ``pixel_values``
    and ``image_grid_thw``. Keeping sequence-length ``token_types``/``image_mask`` in
    ``multi_modal_inputs`` crashes ``extract_multi_modal_inputs`` (``torch.cat`` across
    unequal prompt lengths) and mismatches ``input_ids`` (which includes BOS/EOS/padding).
    ``DeepseekV41Model`` already derives exact ``0-ULP`` ``image_mask`` and image spans
    directly from ``input_ids == 129264`` and ``image_grid_thw``.

    Patches ``AgentLoopWorker``, ``AgentLoopWorkerTQ.__ray_metadata__.modified_class``
    (immune to Ray's ``@ray.remote`` method capture), and module-level
    ``build_multimodal_processor_inputs`` (immune to import order / cloudpickle).
    """
    try:
        import verl.experimental.agent_loop.agent_loop as agent_loop_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return False

    patched_any = _wrap_compute_mm_inputs_on_class(getattr(agent_loop_mod, "AgentLoopWorker", None))

    # VeRL V1 TransferQueue wraps AgentLoopWorker with @ray.remote, which binds
    # inherited methods directly into modified_class.__dict__ at class-creation time.
    try:
        import verl.trainer.ppo.v1.agent_loop_tq as agent_loop_tq_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        agent_loop_tq_mod = None
    if agent_loop_tq_mod is not None:
        tq_actor = getattr(agent_loop_tq_mod, "AgentLoopWorkerTQ", None)
        ray_meta = getattr(tq_actor, "__ray_metadata__", None)
        mod_cls = getattr(ray_meta, "modified_class", None)
        if mod_cls is not None:
            patched_any = _wrap_compute_mm_inputs_on_class(mod_cls) or patched_any
        for base_cls in getattr(mod_cls, "__mro__", ()):
            if base_cls.__name__ == "AgentLoopWorkerTQ":
                patched_any = _wrap_compute_mm_inputs_on_class(base_cls) or patched_any

    # Also wrap module-level build_multimodal_processor_inputs so any Ray actor
    # subclass that captured _compute_multi_modal_inputs before patching still strips
    # sequence-length token_types / image_mask for DeepSeek-V4.1 processors.
    try:
        import verl.utils.tokenizer.tokenizer as verl_tok_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        verl_tok_mod = None
    cur_bmpi = getattr(verl_tok_mod, "build_multimodal_processor_inputs", None) if verl_tok_mod else None
    if cur_bmpi is None:
        cur_bmpi = getattr(agent_loop_mod, "build_multimodal_processor_inputs", None)
    if callable(cur_bmpi):
        if getattr(cur_bmpi, "_deepseek_v41_mm_inputs_patched", False):
            wrapped_bmpi = cur_bmpi
        else:
            orig_bmpi = cur_bmpi

            @wraps(orig_bmpi)
            def _wrapped_build_multimodal_processor_inputs(processor, *args, **kwargs):
                out = orig_bmpi(processor, *args, **kwargs)
                if _is_deepseek_v41_processor(processor) and hasattr(out, "pop"):
                    out.pop("token_types", None)
                    out.pop("image_mask", None)
                return out

            _wrapped_build_multimodal_processor_inputs._deepseek_v41_mm_inputs_patched = True
            _wrapped_build_multimodal_processor_inputs._original_build_multimodal_processor_inputs = orig_bmpi
            wrapped_bmpi = _wrapped_build_multimodal_processor_inputs

        for mod_name in (
            "verl.utils.tokenizer.tokenizer",
            "verl.utils.tokenizer",
            "verl.utils",
            "verl.experimental.agent_loop.agent_loop",
            "verl.trainer.ppo.v1.agent_loop_tq",
            "verl.workers.rollout.schemas",
            "verl.utils.dataset.rl_dataset",
            "verl.utils.tokenizer.continuous_token",
        ):
            reexport_mod = sys.modules.get(mod_name)
            if reexport_mod is not None and hasattr(reexport_mod, "build_multimodal_processor_inputs"):
                reexport_mod.build_multimodal_processor_inputs = wrapped_bmpi
        patched_any = True

    return patched_any


def patch_verl_deepseek_v41_vllm_runtime(*, fp8_w8a8: bool = False) -> bool:
    """Enforce DeepSeek-V4.1 invariant rollout settings inside VeRL's ``vLLMHttpServer``."""
    patch_verl_deepseek_v41_dedup_image_tokens()
    patch_verl_deepseek_v41_agent_loop_mm_inputs()
    try:
        from verl.workers.rollout.vllm_rollout import vllm_async_server
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
        return False

    server_cls = getattr(vllm_async_server, "vLLMHttpServer", None)
    if server_cls is None or not hasattr(server_cls, "_preprocess_engine_kwargs"):
        return False

    mode_key = bool(fp8_w8a8)
    current = server_cls._preprocess_engine_kwargs
    if getattr(current, "_deepseek_v41_invariant_patched", False):
        if getattr(current, "_deepseek_v41_vllm_mode_key", None) == mode_key:
            return True
        orig = getattr(current, "_original_preprocess_engine_kwargs", None)
        if orig is not None:
            current = orig

    def _wrapped_preprocess(self, engine_kwargs):
        current(self, engine_kwargs)
        hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
        if not is_deepseek_v41_config(hf_config):
            return

        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        if engine_kwargs.get("enforce_eager", False):
            raise RuntimeError("DeepSeek-V4.1 invariant VeRL rollout requires CUDA Graphs")
        if engine_kwargs.get("speculative_config") is not None:
            raise RuntimeError(
                "DeepSeek-V4.1 invariant VeRL rollout does not admit speculative decoding"
            )
        if int(engine_kwargs.get("pipeline_parallel_size", 1)) != 1:
            raise RuntimeError("DeepSeek-V4.1 invariant VeRL rollout requires PP=1")

        load_fmt = str(engine_kwargs.get("load_format", "auto") or "auto").strip().lower()
        if load_fmt in _DISALLOWED_DUMMY_LOAD_FORMATS:
            raise RuntimeError(
                "DeepSeek-V4.1 invariant VeRL rollout requires load_format='auto' "
                f"(got {load_fmt!r}) so frozen ViT and 188.83 GiB FP8 Engram tables load from disk"
            )

        requested = _dict_compilation_config(engine_kwargs.get("compilation_config"))
        graph_mode = str(
            requested.get("cudagraph_mode", "FULL_AND_PIECEWISE")
            if isinstance(requested, dict)
            else "FULL_AND_PIECEWISE"
        ).strip()

        additional = dict(engine_kwargs.get("additional_config") or {})
        if mode_key:
            additional["deepseek_v41_fp8_w8a8"] = True
            additional.setdefault("deepseek_v41_fp8_use_ue8m0", True)

        updates: dict[str, Any] = {
            "dtype": "bfloat16",
            "kv_cache_dtype": "bfloat16",
            "enforce_eager": False,
            "compilation_config": build_deepseek_v41_compilation_config(
                requested, cudagraph_mode=graph_mode
            ),
        }
        if additional:
            updates["additional_config"] = additional

        preserve_patterns = deepseek_v41_sleep_preserve_patterns(hf_config, engine_kwargs)
        if preserve_patterns and vllm_supports_sleep_preserve_parameter_names():
            updates["sleep_preserve_parameter_names"] = merge_preserve_patterns(
                engine_kwargs.get("sleep_preserve_parameter_names"),
                preserve_patterns,
            )

        engine_kwargs.update(updates)

    _wrapped_preprocess._deepseek_v41_invariant_patched = True
    _wrapped_preprocess._deepseek_v41_vllm_mode_key = mode_key
    _wrapped_preprocess._original_preprocess_engine_kwargs = current
    server_cls._preprocess_engine_kwargs = _wrapped_preprocess
    return True


__all__ = [
    "DEEPSEEK_V41_ATTN_SPLITTING_OP",
    "DEEPSEEK_V41_BOS_TOKEN",
    "DEEPSEEK_V41_ENGRAM_HASH_SPLITTING_OP",
    "DEEPSEEK_V41_EOS_TOKEN",
    "DEEPSEEK_V41_IMAGE_TOKEN",
    "DEEPSEEK_V41_IMAGE_TOKEN_ID",
    "DEEPSEEK_V41_PAD_TOKEN",
    "DEEPSEEK_V41_PAD_TOKEN_ID",
    "DEEPSEEK_V41_SLEEP_PRESERVE_ENGRAM_PATTERNS",
    "DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS",
    "DEEPSEEK_V41_SLEEP_PRESERVE_VISION_PATTERNS",
    "DEEPSEEK_V41_SPLITTING_OPS",
    "DEEPSEEK_V41_SUPPORTED_ROLLOUT_TP_EP",
    "DeepseekV41VerlProcessor",
    "build_deepseek_v41_compilation_config",
    "build_deepseek_v41_image_token_types",
    "collapse_deepseek_v41_image_tokens",
    "deepseek_v41_sleep_preserve_patterns",
    "is_deepseek_v41_frozen_param_name",
    "normalize_deepseek_v41_expanded_image_tokens",
    "normalize_deepseek_v41_tokenizer_special_tokens",
    "patch_verl_deepseek_v41_agent_loop_mm_inputs",
    "patch_verl_deepseek_v41_dedup_image_tokens",
    "patch_verl_deepseek_v41_hf_processor",
    "patch_verl_deepseek_v41_hf_tokenizer",
    "patch_verl_deepseek_v41_vllm_runtime",
    "render_deepseek_v41_chat_template",
    "validate_and_propagate_deepseek_v41_rollout_config",
]
