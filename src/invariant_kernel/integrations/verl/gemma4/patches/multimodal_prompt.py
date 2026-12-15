# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma 4 dual prompt representation for veRL training and vLLM rollout."""

from __future__ import annotations

from functools import wraps

from .common import _GEMMA4_ROUTE_FLAGS, _route_flag


_IMAGE_BEGIN = 255999
_IMAGE_PATCH = 258880
_IMAGE_END = 258882
_LOGGED = False


def set_collapse_vllm_image_prompts(enabled: bool = True) -> None:
    _GEMMA4_ROUTE_FLAGS["collapse_vllm_image_prompts"] = bool(enabled)


def _enabled() -> bool:
    return _route_flag("collapse_vllm_image_prompts", default=False)


def _collapse_gemma4_image_prompt_ids(prompt_ids: list[int]) -> tuple[list[int], int]:
    """Collapse HF-expanded image spans to vLLM's single raw placeholder."""
    output: list[int] = []
    images = 0
    index = 0
    while index < len(prompt_ids):
        token_id = int(prompt_ids[index])
        if token_id != _IMAGE_BEGIN:
            output.append(token_id)
            index += 1
            continue
        patch_start = index + 1
        patch_end = patch_start
        while patch_end < len(prompt_ids) and int(prompt_ids[patch_end]) == _IMAGE_PATCH:
            patch_end += 1
        if patch_end == patch_start or patch_end >= len(prompt_ids) or int(prompt_ids[patch_end]) != _IMAGE_END:
            raise RuntimeError(
                "Malformed Gemma4 expanded image span in veRL prompt at token "
                f"{index}: patches={patch_end - patch_start}"
            )
        output.append(_IMAGE_PATCH)
        images += 1
        index = patch_end + 1
    return output, images


def _patch_verl_gemma4_vllm_multimodal_prompt() -> None:
    """Send raw placeholders to vLLM while retaining expanded IDs for FSDP."""
    from verl.workers.rollout.llm_server import LLMServerClient

    current = LLMServerClient.generate
    if getattr(current, "_gemma4_multimodal_prompt_patched", False):
        return

    @wraps(current)
    async def _wrapped_generate(self, request_id, *, prompt_ids, image_data=None, **kwargs):
        global _LOGGED
        if not _enabled() or image_data is None:
            return await current(
                self,
                request_id,
                prompt_ids=prompt_ids,
                image_data=image_data,
                **kwargs,
            )
        physical_prompt = [int(token_id) for token_id in prompt_ids]
        rollout_prompt, image_spans = _collapse_gemma4_image_prompt_ids(physical_prompt)
        expected_images = len(image_data)
        if image_spans != expected_images:
            raise RuntimeError(
                "Gemma4 veRL/vLLM image prompt contract mismatch: "
                f"expanded_spans={image_spans}, image_items={expected_images}"
            )
        if not _LOGGED:
            print(
                "Gemma4 vLLM image prompt collapse: "
                f"expanded={len(physical_prompt)} raw={len(rollout_prompt)} images={image_spans}",
                flush=True,
            )
            _LOGGED = True
        return await current(
            self,
            request_id,
            prompt_ids=rollout_prompt,
            image_data=image_data,
            **kwargs,
        )

    _wrapped_generate._gemma4_multimodal_prompt_patched = True
    _wrapped_generate._original_generate = current
    LLMServerClient.generate = _wrapped_generate


__all__ = [name for name in globals() if name.startswith("_") and not name.startswith("__")]

