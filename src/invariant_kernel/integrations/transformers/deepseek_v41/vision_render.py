# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure DeepSeek-V4.1 multimodal chat encoder, image preprocessor, and literal-safe tokenizer.

Lives in ``integrations/transformers/deepseek_v41/`` (strictly acyclic — zero trainer/dataset-helper
or ``verl``/``veomni``/``vllm`` dependencies) so rollout, VeRL processors, ABI helpers, and SFT
share one canonical implementation.

Reproduces the official DeepSeek-V4.1-Flash-1214 wire format and vision preprocessing
contracts bit-for-bit:
  - ``encoding/encoding.py``: literal-safe ``_Prompt`` tokenization (control tokens retain
    exact IDs while user/tool text never hijacks special tokens), V4.1 DSML tool calls
    (``<｜DSML｜ calls>`` / ``<｜DSML｜ invoke>`` / ``<｜DSML｜ parameter>``), numeric
    reasoning-effort prefix in thinking mode, mid-conversation ``<｜System｜>`` handling,
    and tool-message merging/reordering.
  - ``inference/image_processor.py``: ``patch_size=14``, ``downsample_ratio=3``,
    ``max_image_tokens=1024``, ``min_pixels=295936``, ``max_wh_ratio=None``,
    ``ImageOps.pad(..., color=(127, 127, 127))``, ``((x / 255.0) - 0.5) / 0.5`` in BF16,
    patches ``[n_vit_h * n_vit_w, 3, 14, 14]``, and LLM image-token span layout
    ``[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]``
    carrying ``<｜deepseek_image｜>`` (``129264``) across all 4 delimiter/content span types.
  - Exact ``token_types`` (``TEXT=-1``, ``0..3`` on image spans) and ``image_mask``
    (``token_types >= 0``) so Engram (``engram_mask = ~image_mask``) and MoE router
    ``bias_vl`` align 0-ULP with vLLM rollout.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import copy
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from string import Formatter
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch


DEEPSEEK_V41_VOCAB_SIZE: int = 129280
DEEPSEEK_V41_BOS_TOKEN: str = "<｜begin▁of▁sentence｜>"
DEEPSEEK_V41_BOS_TOKEN_ID: int = 0
DEEPSEEK_V41_EOS_TOKEN: str = "<｜end▁of▁sentence｜>"
DEEPSEEK_V41_EOS_TOKEN_ID: int = 1
DEEPSEEK_V41_PAD_TOKEN: str = "<｜▁pad▁｜>"
DEEPSEEK_V41_PAD_TOKEN_ID: int = 2
DEEPSEEK_V41_SYSTEM_TOKEN: str = "<｜System｜>"
DEEPSEEK_V41_USER_TOKEN: str = "<｜User｜>"
DEEPSEEK_V41_ASSISTANT_TOKEN: str = "<｜Assistant｜>"
DEEPSEEK_V41_LATEST_REMINDER_TOKEN: str = "<｜latest_reminder｜>"
DEEPSEEK_V41_THINKING_START_TOKEN: str = "<think>"
DEEPSEEK_V41_THINKING_END_TOKEN: str = "</think>"
DEEPSEEK_V41_DSML_TOKEN: str = "｜DSML｜"
DEEPSEEK_V41_IMAGE_TOKEN: str = "<｜deepseek_image｜>"
DEEPSEEK_V41_IMAGE_TOKEN_ID: int = 129264

DEEPSEEK_V41_PATCH_SIZE: int = 14
DEEPSEEK_V41_DOWNSAMPLE_RATIO: int = 3
DEEPSEEK_V41_MAX_IMAGE_TOKENS: int = 1024
DEEPSEEK_V41_MIN_PIXELS: int = 295936
DEEPSEEK_V41_MAX_WH_RATIO: float | None = None

TOKEN_TYPE_TEXT: int = -1
TOKEN_TYPE_IMAGE_START: int = 0
TOKEN_TYPE_IMAGE: int = 1
TOKEN_TYPE_IMAGE_NEW_LINE: int = 2
TOKEN_TYPE_IMAGE_END: int = 3

_TOOL_CALLS_BLOCK_NAME: str = " calls"
_TOOL_CALL_TAG_NAME: str = " invoke"
_TOOL_PARAMETER_TAG_NAME: str = " parameter"

_TOOL_CALL_TEMPLATE: str = (
    '<{dsml_token}{tool_call_tag_name} name="{name}">\n{arguments}\n</{dsml_token}{tool_call_tag_name}>'
)
_TOOL_CALLS_TEMPLATE: str = (
    "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>"
)
_TOOL_PARAMETER_TEMPLATE: str = (
    '<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">'
    "{value}</{dsml_token}{tool_parameter_tag_name}>"
)
_TOOL_OUTPUT_TEMPLATE: str = "<tool_result>{content}</tool_result>"
_RESPONSE_FORMAT_TEMPLATE: str = (
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
)
_REASONING_EFFORT_TEMPLATE: str = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_MAPPINGS: dict[str, int] = {
    "low": 50,
    "high": 75,
    "max": 100,
}
DEFAULT_REASONING_EFFORT: str = "high"

_DS_TASK_SP_TOKENS: dict[str, str] = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}

_TOOLS_TEMPLATE: str = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""

_GROUNDING_TOKENS: tuple[str, ...] = (
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
)
_GROUNDING_PATTERN = re.compile("|".join(re.escape(tok) for tok in _GROUNDING_TOKENS))


# ---------------------------------------------------------------------------
# Literal-Safe Prompt Carrier (matching encoding/encoding.py)
# ---------------------------------------------------------------------------


class DeepseekV41Prompt(str):
    """Prompt string carrying exact template control-token character spans."""

    special_spans: tuple[tuple[int, int], ...]

    def __new__(
        cls,
        text: str,
        special_spans: tuple[tuple[int, int], ...] = (),
    ) -> DeepseekV41Prompt:
        result = super().__new__(cls, text)
        result.special_spans = special_spans
        return result

    def __add__(self, other: str) -> DeepseekV41Prompt:
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([self, other])

    def __radd__(self, other: str) -> DeepseekV41Prompt:
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([other, self])


def _join_prompts(parts: Iterable[str], separator: str = "") -> DeepseekV41Prompt:
    texts: list[str] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for part in parts:
        if texts:
            offset += len(separator)
        if isinstance(part, DeepseekV41Prompt):
            spans.extend((start + offset, end + offset) for start, end in part.special_spans)
        texts.append(part)
        offset += len(part)
    return DeepseekV41Prompt(separator.join(texts), tuple(spans))


def _special(text: str) -> DeepseekV41Prompt:
    return DeepseekV41Prompt(text, ((0, len(text)),) if text else ())


def _format_prompt(template: str, **values: object) -> DeepseekV41Prompt:
    parts: list[str] = []
    for literal, field, format_spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is not None:
            if format_spec or conversion is not None:
                raise ValueError("Format specs/conversions are not supported in V4.1 prompt templates")
            value = values[field]
            parts.append(value if isinstance(value, DeepseekV41Prompt) else format(value, ""))
    return _join_prompts(parts)


def _assistant_content(text: str) -> DeepseekV41Prompt:
    spans = list(text.special_spans) if isinstance(text, DeepseekV41Prompt) else []
    spans.extend(match.span() for match in _GROUNDING_PATTERN.finditer(text))
    return DeepseekV41Prompt(text, tuple(sorted(spans)))


def _copy_message_preserving_images(value: Any) -> Any:
    """Deep-copy message containers while keeping PIL images by reference and stripping prompt spans."""
    if isinstance(value, DeepseekV41Prompt):
        return str(value)
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        return {k: _copy_message_preserving_images(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_message_preserving_images(item) for item in value]
    return copy.deepcopy(value)


@lru_cache(maxsize=4)
def _literal_tokenizer(
    backend: Any,
    _model_vocab_size: int,
    _added_token_count: int,
) -> tuple[Any, dict[str, int]]:
    """Build a literal-only copy of a Hugging Face fast tokenizer backend (``added_tokens=[]``)."""
    data = json.loads(backend.to_str())
    special_ids = {token["content"]: int(token["id"]) for token in data["added_tokens"]}
    data["added_tokens"] = []
    data["padding"] = None
    data["truncation"] = None
    return type(backend).from_str(json.dumps(data, ensure_ascii=False)), special_ids


def tokenize_deepseek_v41_prompt(prompt: DeepseekV41Prompt, tokenizer: Any) -> list[int]:
    """Tokenize an intact :class:`DeepseekV41Prompt` identically to ``encoding.tokenize_prompt``."""
    ids, _ = tokenize_deepseek_v41_prompt_with_supervision(prompt, tokenizer, ())
    return ids


def tokenize_deepseek_v41_prompt_with_supervision(
    prompt: DeepseekV41Prompt,
    tokenizer: Any,
    supervised_char_spans: Sequence[tuple[int, int]],
) -> tuple[list[int], list[bool]]:
    """Tokenize ``prompt`` with literal-text protection and exact per-token supervision mask."""
    if not isinstance(prompt, DeepseekV41Prompt):
        raise TypeError("Expected an intact DeepseekV41Prompt from encode_deepseek_v41_messages()")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise TypeError("DeepSeek-V4.1 prompt tokenization requires a Hugging Face fast tokenizer")
    plain, special_ids = _literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )

    spans = tuple(supervised_char_spans)

    def _overlaps(start: int, end: int) -> bool:
        return any(start < se and end > ss for ss, se in spans)

    def _encode_gap(gap_start: int, gap_end: int) -> None:
        if gap_end <= gap_start:
            return
        enc = plain.encode(prompt[gap_start:gap_end], add_special_tokens=False)
        gap_ids = enc.ids
        if not spans:
            token_ids.extend(gap_ids)
            sup_mask.extend([False] * len(gap_ids))
            return
        if any(ss <= gap_start and gap_end <= se for ss, se in spans):
            token_ids.extend(gap_ids)
            sup_mask.extend([True] * len(gap_ids))
            return
        if not _overlaps(gap_start, gap_end):
            token_ids.extend(gap_ids)
            sup_mask.extend([False] * len(gap_ids))
            return
        for tid, (rel_s, rel_e) in zip(gap_ids, enc.offsets, strict=True):
            abs_s = gap_start + int(rel_s)
            abs_e = gap_start + int(rel_e)
            token_ids.append(int(tid))
            sup_mask.append((abs_e > abs_s) and _overlaps(abs_s, abs_e))

    token_ids: list[int] = []
    sup_mask: list[bool] = []
    cursor = 0
    for start, end in prompt.special_spans:
        _encode_gap(cursor, start)
        token_text = prompt[start:end]
        if token_text not in special_ids:
            raise ValueError(f"Tokenizer does not define DeepSeek-V4.1 control token {token_text!r}")
        token_ids.append(special_ids[token_text])
        sup_mask.append(bool(spans) and _overlaps(start, end))
        cursor = end
    _encode_gap(cursor, len(prompt))
    return token_ids, sup_mask


# ---------------------------------------------------------------------------
# Vision Grid Planning & Patch Preprocessing (matching inference/image_processor.py)
# ---------------------------------------------------------------------------


def num_deepseek_v41_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    """Return total LLM sequence tokens occupied by one image span (including delimiters)."""
    return int(n_llm_h) * (int(n_llm_w) + 1) + 2


def deepseek_v41_llm_grid(
    best_height: int,
    best_width: int,
    patch_size: int = DEEPSEEK_V41_PATCH_SIZE,
    downsample_ratio: int = DEEPSEEK_V41_DOWNSAMPLE_RATIO,
) -> tuple[int, int]:
    """Return ``(n_llm_h, n_llm_w)`` produced by the 3x3 aligner for ``(best_height, best_width)``."""
    return (
        math.ceil((int(best_height) // int(patch_size)) / int(downsample_ratio)),
        math.ceil((int(best_width) // int(patch_size)) / int(downsample_ratio)),
    )


def solve_deepseek_v41_resize_ratio(
    height: int,
    width: int,
    patch_size: int = DEEPSEEK_V41_PATCH_SIZE,
    downsample_ratio: int = DEEPSEEK_V41_DOWNSAMPLE_RATIO,
    max_n_token: int = DEEPSEEK_V41_MAX_IMAGE_TOKENS,
) -> tuple[int, int]:
    """Largest aspect-preserving ``(best_height, best_width)`` fitting within ``max_n_token``."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def safe_resize_deepseek_v41(
    height: int,
    width: int,
    best_height: int,
    best_width: int,
    patch_size: int = DEEPSEEK_V41_PATCH_SIZE,
    downsample_ratio: int = DEEPSEEK_V41_DOWNSAMPLE_RATIO,
    max_n_token: int = DEEPSEEK_V41_MAX_IMAGE_TOKENS,
) -> tuple[int, int, int, int]:
    """Shrink ``(best_height, best_width)`` until ``num_deepseek_v41_image_tokens <= max_n_token``."""
    n_llm_h, n_llm_w = deepseek_v41_llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_deepseek_v41_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_deepseek_v41_resize_ratio(
            height, width, patch_size, downsample_ratio, max_n_token
        )
        n_llm_h, n_llm_w = deepseek_v41_llm_grid(best_height, best_width, patch_size, downsample_ratio)
        if num_deepseek_v41_image_tokens(n_llm_h, n_llm_w) > max_n_token:
            raise ValueError(
                f"Failed to bound image tokens ({num_deepseek_v41_image_tokens(n_llm_h, n_llm_w)}) "
                f"<= max_n_token ({max_n_token})"
            )
    return n_llm_h, n_llm_w, best_height, best_width


def plan_deepseek_v41_image_grid(
    width: int,
    height: int,
    *,
    patch_size: int = DEEPSEEK_V41_PATCH_SIZE,
    downsample_ratio: int = DEEPSEEK_V41_DOWNSAMPLE_RATIO,
    max_image_tokens: int = DEEPSEEK_V41_MAX_IMAGE_TOKENS,
    min_pixels: int = DEEPSEEK_V41_MIN_PIXELS,
    max_wh_ratio: float | None = DEEPSEEK_V41_MAX_WH_RATIO,
) -> tuple[int, int, int, int]:
    """Return ``(n_llm_h, n_llm_w, best_height, best_width)`` matching ``inference/image_processor.py``."""
    w = int(width)
    h = int(height)
    p = int(patch_size)
    if max_wh_ratio is not None and w > h * max_wh_ratio:
        w = int(h * max_wh_ratio)
    if 0 < w * h < min_pixels:
        ratio = (min_pixels / (w * h)) ** 0.5
        w = int(w * ratio)
        h = int(h * ratio)
    best_width = math.ceil(w / p) * p
    best_height = math.ceil(h / p) * p
    return safe_resize_deepseek_v41(
        h, w, best_height, best_width, p, int(downsample_ratio), int(max_image_tokens)
    )


def deepseek_v41_image_token_types(n_llm_h: int, n_llm_w: int) -> torch.LongTensor:
    """Build exact image span token types: ``[START] + ([IMAGE]*W + [NEW_LINE])*H + [END]``."""
    types = [TOKEN_TYPE_IMAGE_START]
    types += ([TOKEN_TYPE_IMAGE] * int(n_llm_w) + [TOKEN_TYPE_IMAGE_NEW_LINE]) * int(n_llm_h)
    types.append(TOKEN_TYPE_IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def preprocess_deepseek_v41_image(
    image: Image.Image,
    *,
    patch_size: int = DEEPSEEK_V41_PATCH_SIZE,
    downsample_ratio: int = DEEPSEEK_V41_DOWNSAMPLE_RATIO,
    max_image_tokens: int = DEEPSEEK_V41_MAX_IMAGE_TOKENS,
    min_pixels: int = DEEPSEEK_V41_MIN_PIXELS,
    max_wh_ratio: float | None = DEEPSEEK_V41_MAX_WH_RATIO,
) -> tuple[torch.Tensor, int, int, int, int, torch.LongTensor]:
    """Transform a PIL image into exact DeepSeek-V4.1 BF16 ViT patches and token types.

    Returns ``(patches [n_vit_h * n_vit_w, 3, 14, 14] bf16, n_vit_h, n_vit_w, n_llm_h, n_llm_w, types)``.
    Bit-for-bit identical to ``inference/image_processor.py::load_image``.
    """
    p = int(patch_size)
    rgb = image.convert("RGB")
    n_llm_h, n_llm_w, best_height, best_width = plan_deepseek_v41_image_grid(
        rgb.width,
        rgb.height,
        patch_size=p,
        downsample_ratio=downsample_ratio,
        max_image_tokens=max_image_tokens,
        min_pixels=min_pixels,
        max_wh_ratio=max_wh_ratio,
    )
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if max_wh_ratio is not None and rgb.width >= max_wh_ratio * rgb.height:
        resized = rgb.resize((best_width, best_height))
    else:
        resized = ImageOps.pad(rgb, (best_width, best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(resized, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = (
        x.reshape(3, n_vit_h, p, n_vit_w, p)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, p, p)
        .contiguous()
    )
    types = deepseek_v41_image_token_types(n_llm_h, n_llm_w)
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w, types


# ---------------------------------------------------------------------------
# Chat Formatting & Tool Serialization (matching encoding/encoding.py)
# ---------------------------------------------------------------------------


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=True)


def _split_tool_name(name: str, namespace: str | None = None) -> tuple[str | None, str]:
    prefix, sep, bare_name = name.partition("::")
    if sep:
        if namespace not in (None, prefix):
            raise ValueError(f"Conflicting tool namespaces: {namespace} != {prefix}")
        namespace, name = prefix, bare_name
    if "::" in name or (namespace is not None and "::" in namespace):
        raise ValueError(f"Tool name/namespace must not contain '::': {namespace}::{name}")
    return namespace, name


def _tool_name_for_encoding(tool: dict[str, Any]) -> str:
    namespace = tool.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace["name"]
    namespace, name = _split_tool_name(tool["name"], namespace)
    return name if namespace is None else f"{namespace}::{name}"


def _tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    functions: list[dict[str, Any]] = []
    for tool in tools:
        if "function" in tool and isinstance(tool["function"], dict):
            function = dict(tool["function"])
        else:
            function = dict(tool)
        if tool.get("namespace") is not None:
            function["namespace"] = tool["namespace"]
        function["name"] = _tool_name_for_encoding(function)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = namespace["description"] + "\n" + (function.get("description") or "")
        functions.append(function)
    return functions


def _tool_calls_from_openai_format(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        namespace, name = _split_tool_name(
            function["name"],
            tool_call.get("namespace") or function.get("namespace"),
        )
        call: dict[str, Any] = {"name": name, "arguments": function["arguments"]}
        if namespace is not None:
            call["namespace"] = namespace
        calls.append(call)
    return calls


def _render_reasoning_effort(
    index: int,
    thinking_mode: str,
    effort: str | int | None,
) -> str:
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    if isinstance(effort, str):
        if effort not in REASONING_EFFORT_MAPPINGS:
            raise ValueError(
                f"Invalid reasoning_effort={effort!r}; expected int in [1, 100] or {list(REASONING_EFFORT_MAPPINGS)}"
            )
        budget = REASONING_EFFORT_MAPPINGS[effort]
    elif isinstance(effort, int) and not isinstance(effort, bool) and 1 <= effort <= 100:
        budget = effort
    else:
        raise ValueError(
            f"Invalid reasoning_effort={effort!r}; expected int in [1, 100] or {list(REASONING_EFFORT_MAPPINGS)}"
        )
    if index == 0 and thinking_mode == "thinking":
        return _REASONING_EFFORT_TEMPLATE.format(budget=budget)
    return ""


def _render_tools(tools: list[dict[str, Any]]) -> DeepseekV41Prompt:
    tools_json = [_to_json(t) for t in tools]
    return _format_prompt(
        _TOOLS_TEMPLATE,
        tool_schemas="\n".join(tools_json),
        dsml_token=_special(DEEPSEEK_V41_DSML_TOKEN),
        tc_block_name=_TOOL_CALLS_BLOCK_NAME,
        tool_call_tag_name=_TOOL_CALL_TAG_NAME,
        tool_parameter_tag_name=_TOOL_PARAMETER_TAG_NAME,
        thinking_start_token=_special(DEEPSEEK_V41_THINKING_START_TOKEN),
        thinking_end_token=_special(DEEPSEEK_V41_THINKING_END_TOKEN),
    )


def _encode_arguments_to_dsml(tool_call: dict[str, Any]) -> DeepseekV41Prompt:
    arguments = tool_call["arguments"]
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call["arguments"]}

    parts: list[DeepseekV41Prompt] = []
    for k, v in arguments.items():
        parts.append(
            _format_prompt(
                _TOOL_PARAMETER_TEMPLATE,
                dsml_token=_special(DEEPSEEK_V41_DSML_TOKEN),
                tool_parameter_tag_name=_TOOL_PARAMETER_TAG_NAME,
                key=_assistant_content(str(k)),
                is_str="true" if isinstance(v, str) else "false",
                value=_assistant_content(v if isinstance(v, str) else _to_json(v)),
            )
        )
    return _join_prompts(parts, "\n")


def _validate_no_image_sp_tokens(msg: dict[str, Any]) -> None:
    content = msg.get("content")
    if isinstance(content, str) and DEEPSEEK_V41_IMAGE_TOKEN in content:
        raise ValueError(
            f"Message content contains image special token '{DEEPSEEK_V41_IMAGE_TOKEN}'. "
            "Images should be provided as image content blocks."
        )
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and DEEPSEEK_V41_IMAGE_TOKEN in reasoning:
        raise ValueError(
            f"reasoning_content contains image special token '{DEEPSEEK_V41_IMAGE_TOKEN}'"
        )


def _merge_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = _copy_message_preserving_images(raw_msg)
        role = msg.get("role")
        if role == "model":
            role = "assistant"
            msg["role"] = "assistant"
        if role == "tool":
            content = msg.get("content", "")
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content,
            }
            if merged and merged[-1].get("role") == "user" and "content_blocks" in merged[-1]:
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append({"role": "user", "content_blocks": [tool_block]})
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                content = msg.get("content", "")
                content_blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                msg["content_blocks"] = content_blocks
                merged.append(msg)
        else:
            merged.append(msg)
    return merged


def _sort_tool_results_by_call_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_tool_call_order: dict[str, int] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx
        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [b for b in msg["content_blocks"] if b.get("type") == "tool_result"]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                s_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[s_idx])
                        s_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks
    return messages


def _is_image_block(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") in ("image", "image_url", "input_image")


def _process_image_blocks(
    blocks: list[Any],
) -> tuple[list[Any], list[Any]]:
    new_blocks: list[Any] = []
    images: list[Any] = []
    for block in blocks:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if _is_image_block(block):
            new_blocks.append({"type": "text", "text": _special(DEEPSEEK_V41_IMAGE_TOKEN)})
            images.append(block.get("image") if "image" in block else block)
        elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            b_copy = copy.copy(block)
            b_copy["content"], nested = _process_image_blocks(block["content"])
            new_blocks.append(b_copy)
            images.extend(nested)
        elif block.get("type") in ("text", "input_text"):
            text = block.get("text") or ""
            if DEEPSEEK_V41_IMAGE_TOKEN in text:
                raise ValueError(
                    f"Text block contains image placeholder '{DEEPSEEK_V41_IMAGE_TOKEN}'. "
                    "Images should be separate content blocks."
                )
            b_copy = copy.copy(block)
            b_copy["type"] = "text"
            new_blocks.append(b_copy)
        else:
            new_blocks.append(block)
    return new_blocks, images


def _process_image_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Any]]:
    processed: list[dict[str, Any]] = []
    images: list[Any] = []
    for raw_msg in messages:
        msg = _copy_message_preserving_images(raw_msg)
        _validate_no_image_sp_tokens(msg)
        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")
        if msg.get("content_blocks"):
            msg["content_blocks"], msg_images = _process_image_blocks(msg["content_blocks"])
            images.extend(msg_images)
            if not isinstance(msg.get("content"), str):
                texts = [
                    block.get("text", "")
                    for block in msg["content_blocks"]
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                msg["content"] = _join_prompts(texts, "\n\n")
        processed.append(msg)
    return processed, images


def _find_last_user_index(messages: list[dict[str, Any]]) -> int:
    last_user_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role == "user" or (role == "system" and idx > 0):
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                isinstance(block, dict) and block.get("type") in ("text", "image", "image_url", "input_image")
                for block in content_blocks
            ):
                continue
            last_user_idx = idx
            break
    return last_user_idx


def _drop_thinking_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_user_idx = _find_last_user_index(messages)
    keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results"}
    result: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            m_copy = copy.copy(msg)
            m_copy.pop("reasoning_content", None)
            result.append(m_copy)
    return result


def _render_single_message(
    index: int,
    messages: list[dict[str, Any]],
    *,
    thinking_mode: str,
    drop_thinking: bool,
    reasoning_effort: str | int | None,
) -> tuple[DeepseekV41Prompt, int, int]:
    """Render one message and return ``(prompt, assistant_body_start_rel, assistant_body_end_rel)``."""
    msg = messages[index]
    last_user_idx = _find_last_user_index(messages)

    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content")
    wo_eos = bool(msg.get("wo_eos", False))

    if tools:
        tools = _tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = _tool_calls_from_openai_format(tool_calls)

    effort_prompt = _render_reasoning_effort(index, thinking_mode, reasoning_effort)
    prompt: DeepseekV41Prompt = _special(
        DEEPSEEK_V41_SYSTEM_TOKEN if index == 0 and (effort_prompt or role == "system") else ""
    )
    prompt += effort_prompt
    body_start = len(prompt)
    body_end = body_start

    if role == "system":
        if index > 0:
            prompt += _special(DEEPSEEK_V41_SYSTEM_TOKEN)
        prompt += _format_prompt("{content}", content=content or "")
        if tools:
            prompt += "\n\n" + _render_tools(tools)
        if response_format:
            prompt += "\n\n" + _RESPONSE_FORMAT_TEMPLATE.format(schema=_to_json(response_format))

    elif role == "user":
        prompt += _special(DEEPSEEK_V41_USER_TOKEN)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts: list[Any] = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text", ""))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if isinstance(b, dict) and b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type') if isinstance(b, dict) else type(b).__name__}]")
                        tool_content = _join_prompts(text_parts, "\n\n")
                    parts.append(_format_prompt(_TOOL_OUTPUT_TEMPLATE, content=tool_content))
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += _join_prompts(parts, "\n\n")
        else:
            prompt += content or ""

    elif role == "latest_reminder":
        prompt += _special(DEEPSEEK_V41_LATEST_REMINDER_TOKEN) + _format_prompt(
            "{content}", content=content or ""
        )

    elif role == "assistant":
        thinking_part: str | DeepseekV41Prompt = ""
        tc_content: str | DeepseekV41Prompt = ""

        if tool_calls:
            tc_list = [
                _format_prompt(
                    _TOOL_CALL_TEMPLATE,
                    dsml_token=_special(DEEPSEEK_V41_DSML_TOKEN),
                    tool_call_tag_name=_TOOL_CALL_TAG_NAME,
                    name=_tool_name_for_encoding(tc),
                    arguments=_encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content = "\n\n" + _format_prompt(
                _TOOL_CALLS_TEMPLATE,
                dsml_token=_special(DEEPSEEK_V41_DSML_TOKEN),
                tool_calls=_join_prompts(tc_list, "\n"),
                tc_block_name=_TOOL_CALLS_BLOCK_NAME,
            )

        summary_content = _assistant_content(content or "")
        rc = _assistant_content(reasoning_content or "")
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None

        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = _format_prompt("{reasoning_content}", reasoning_content=rc) + _special(
                    DEEPSEEK_V41_THINKING_END_TOKEN
                )

        body_start = len(prompt)
        if wo_eos:
            prompt += _format_prompt(
                "{reasoning}{content}{tool_calls}",
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += _format_prompt(
                "{reasoning}{content}{tool_calls}{eos}",
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
                eos=_special(DEEPSEEK_V41_EOS_TOKEN),
            )
        body_end = len(prompt)
    else:
        raise ValueError(f"Unsupported DeepSeek-V4.1 message role: {role!r}")

    # Append transition tokens when followed by assistant/latest_reminder or at end of conversation.
    if index + 1 < len(messages) and messages[index + 1].get("role") not in (
        "assistant",
        "latest_reminder",
    ):
        return prompt, body_start, body_end

    task = msg.get("task")
    if task is not None:
        if task not in _DS_TASK_SP_TOKENS:
            raise ValueError(f"Invalid DeepSeek-V4.1 task: {task!r}")
        task_sp_token = _DS_TASK_SP_TOKENS[task]
        if task != "action":
            prompt += _special(task_sp_token)
        else:
            prompt += _special(DEEPSEEK_V41_ASSISTANT_TOKEN)
            prompt += _special(
                DEEPSEEK_V41_THINKING_END_TOKEN
                if thinking_mode != "thinking"
                else DEEPSEEK_V41_THINKING_START_TOKEN
            )
            prompt += _special(task_sp_token)
    elif role == "user" or (role == "system" and index > 0):
        prompt += _special(DEEPSEEK_V41_ASSISTANT_TOKEN)
        if not drop_thinking and thinking_mode == "thinking":
            prompt += _special(DEEPSEEK_V41_THINKING_START_TOKEN)
        elif drop_thinking and thinking_mode == "thinking" and index >= last_user_idx:
            prompt += _special(DEEPSEEK_V41_THINKING_START_TOKEN)
        else:
            prompt += _special(DEEPSEEK_V41_THINKING_END_TOKEN)

    return prompt, body_start, body_end


def encode_deepseek_v41_messages(
    messages: list[dict[str, Any]],
    *,
    thinking_mode: str = "thinking",
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | int | None = None,
    tools: list[dict[str, Any]] | None = None,
    supervise_assistant_turns: str | None = None,
) -> tuple[DeepseekV41Prompt, list[Any], list[tuple[int, int]]]:
    """Encode messages into ``(prompt, ordered_images, supervised_char_spans)``.

    Matches ``encoding/encoding.py::encode_messages`` character-for-character and span-for-span,
    while additionally recording exact ``(char_start, char_end)`` supervision spans for
    assistant bodies when ``supervise_assistant_turns`` is ``"final"`` or ``"all"``.
    """
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f"thinking_mode must be 'chat' or 'thinking', got {thinking_mode!r}")

    for msg in messages:
        _validate_no_image_sp_tokens(msg)

    merged = _merge_tool_messages(messages)
    merged = _sort_tool_results_by_call_order(merged)
    if tools and not any(m.get("tools") for m in merged):
        if merged and merged[0].get("role") == "system":
            merged[0]["tools"] = copy.deepcopy(tools)
        else:
            merged.insert(0, {"role": "system", "content": "", "tools": copy.deepcopy(tools)})

    processed, ordered_images = _process_image_messages(merged)

    effective_drop_thinking = bool(drop_thinking)
    if any(m.get("tools") for m in processed):
        effective_drop_thinking = False

    if thinking_mode == "thinking" and effective_drop_thinking:
        processed = _drop_thinking_messages(processed)

    assistant_indices = [i for i, m in enumerate(processed) if m.get("role") == "assistant"]
    if supervise_assistant_turns == "final":
        supervised_set = set(assistant_indices[-1:]) if assistant_indices else set()
    elif supervise_assistant_turns == "all":
        supervised_set = set(assistant_indices)
    else:
        supervised_set = set()

    parts: list[DeepseekV41Prompt] = []
    if add_default_bos_token:
        parts.append(_special(DEEPSEEK_V41_BOS_TOKEN))
    cursor = sum(len(p) for p in parts)
    supervised_spans: list[tuple[int, int]] = []

    for idx in range(len(processed)):
        piece, body_s, body_e = _render_single_message(
            idx,
            processed,
            thinking_mode=thinking_mode,
            drop_thinking=effective_drop_thinking,
            reasoning_effort=reasoning_effort,
        )
        parts.append(piece)
        if idx in supervised_set and body_e > body_s:
            supervised_spans.append((cursor + body_s, cursor + body_e))
        cursor += len(piece)

    return _join_prompts(parts), ordered_images, supervised_spans


# ---------------------------------------------------------------------------
# Tokenizer Loader
# ---------------------------------------------------------------------------


def load_deepseek_v41_tokenizer(
    model_name_or_path: str | Path,
) -> Any:
    """Load DeepSeek-V4.1's fast tokenizer with canonical ``bos=0, eos=1, pad=2`` special tokens."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    model_dir = Path(model_name_or_path)
    tok_json = model_dir / "tokenizer.json"
    if tok_json.is_file():
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_json),
            bos_token=DEEPSEEK_V41_BOS_TOKEN,
            eos_token=DEEPSEEK_V41_EOS_TOKEN,
            pad_token=DEEPSEEK_V41_PAD_TOKEN,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(model_name_or_path))
        if tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
            pad_id = tokenizer.convert_tokens_to_ids(DEEPSEEK_V41_PAD_TOKEN)
            if pad_id is not None and int(pad_id) == DEEPSEEK_V41_PAD_TOKEN_ID:
                tokenizer.pad_token = DEEPSEEK_V41_PAD_TOKEN
    return tokenizer


__all__ = [
    "DEEPSEEK_V41_ASSISTANT_TOKEN",
    "DEEPSEEK_V41_BOS_TOKEN",
    "DEEPSEEK_V41_BOS_TOKEN_ID",
    "DEEPSEEK_V41_DOWNSAMPLE_RATIO",
    "DEEPSEEK_V41_DSML_TOKEN",
    "DEEPSEEK_V41_EOS_TOKEN",
    "DEEPSEEK_V41_EOS_TOKEN_ID",
    "DEEPSEEK_V41_IMAGE_TOKEN",
    "DEEPSEEK_V41_IMAGE_TOKEN_ID",
    "DEEPSEEK_V41_LATEST_REMINDER_TOKEN",
    "DEEPSEEK_V41_MAX_IMAGE_TOKENS",
    "DEEPSEEK_V41_MAX_WH_RATIO",
    "DEEPSEEK_V41_MIN_PIXELS",
    "DEEPSEEK_V41_PAD_TOKEN",
    "DEEPSEEK_V41_PAD_TOKEN_ID",
    "DEEPSEEK_V41_PATCH_SIZE",
    "DEEPSEEK_V41_SYSTEM_TOKEN",
    "DEEPSEEK_V41_THINKING_END_TOKEN",
    "DEEPSEEK_V41_THINKING_START_TOKEN",
    "DEEPSEEK_V41_USER_TOKEN",
    "DEEPSEEK_V41_VOCAB_SIZE",
    "DEFAULT_REASONING_EFFORT",
    "DeepseekV41Prompt",
    "REASONING_EFFORT_MAPPINGS",
    "TOKEN_TYPE_IMAGE",
    "TOKEN_TYPE_IMAGE_END",
    "TOKEN_TYPE_IMAGE_NEW_LINE",
    "TOKEN_TYPE_IMAGE_START",
    "TOKEN_TYPE_TEXT",
    "deepseek_v41_image_token_types",
    "deepseek_v41_llm_grid",
    "encode_deepseek_v41_messages",
    "load_deepseek_v41_tokenizer",
    "num_deepseek_v41_image_tokens",
    "plan_deepseek_v41_image_grid",
    "preprocess_deepseek_v41_image",
    "safe_resize_deepseek_v41",
    "solve_deepseek_v41_resize_ratio",
    "tokenize_deepseek_v41_prompt",
    "tokenize_deepseek_v41_prompt_with_supervision",
]
