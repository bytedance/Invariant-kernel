# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Lazy r12 compatibility seams, safe before Ray sets CUDA visibility.

Keep this module stdlib-only (relying on ``qwen3_8.__init__``'s lazy PEP 562
exports so importing this hook never loads Torch or framework providers).
The successful Q38 default worker hook used this same delayed-import pattern.
"""
import asyncio
from collections.abc import Mapping
import dataclasses
import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
import types

from invariant_kernel.integrations.verl.sleep_preserve import (
    merge_preserve_patterns,
    vllm_supports_sleep_preserve_parameter_names,
)
from invariant_kernel.kernels.qwen38.spec import (
    is_qwen4_35b_config,
    is_qwen4_family_config,
)

_TARGETS = {
    "verl.base_config",
    "verl.utils.attention_utils",
    "verl.utils.tokenizer.tokenizer",
    "verl.workers.engine.veomni.utils",
    "verl.workers.rollout.utils",
    "vllm.model_executor.layers.fused_moe.layer",
    "vllm.model_executor.model_loader.reload.layerwise",
    "vllm.models.qwen4_exp.nvidia.model_state",
    "verl.workers.rollout.vllm_rollout.vllm_async_server",
}
_INSTALLED = False

# Reference full parameter path fallback used to mirror vLLM UVAOffloader segment matching.
_NGRAM_EMBEDDING_PARAM_PATH = (
    ".language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight."
)
_QWEN38_GPU_PLE_PRESERVE_PATTERNS = (
    "*.ple.kv_proj.*",
    "*.ple.norm_*",
    "*.ple.conv1d.*",
)
_QWEN4_VL_TOKEN_INDEX = {
    "IMAGE_INPUT_INDEX": 248056,
    "VIDEO_INPUT_INDEX": 248057,
}


def _ngram_embedding_param_paths(hf_config=None) -> tuple[str, ...]:
    """Derive canonical PLE ``ngram_embedding`` parameter paths from 1-indexed ``ple_layer_ids``.

    HF (``modeling_qwen4_exp.py``) and vLLM (``vllm.models.qwen4_exp.nvidia.model``)
    index ``ple_layer_ids`` as ``layer_idx + 1`` (so ``ple_layer_ids=[2]`` maps to
    0-indexed ``layers.1``).
    """
    text_cfg = getattr(hf_config, "text_config", hf_config) if hf_config is not None else None
    raw_ids = getattr(text_cfg, "ple_layer_ids", None) if text_cfg is not None else None
    if raw_ids is not None:
        layer_ids = [int(layer_id) for layer_id in raw_ids]
        if layer_ids:
            return tuple(
                f".language_model.model.layers.{layer_id - 1 if layer_id > 0 else layer_id}"
                ".ple.ple_embedding.ngram_embedding.weight."
                for layer_id in layer_ids
            )
    return (_NGRAM_EMBEDDING_PARAM_PATH,)


def patch_verl_qwen4_dedup_image_tokens_module(module) -> None:
    """Extend VeRL ``dedup_image_tokens`` to collapse ``Qwen4VLProcessor`` media placeholders.

    ``verl==0.10.0`` switches on ``processor.__class__.__name__`` and only matches
    ``Qwen{2,2_5,3}VLProcessor`` and ``Gemma4Processor``, leaving ``Qwen4VLProcessor``
    prompts un-deduplicated so vLLM expands the first ``<|image_pad|>`` into N tokens
    while retaining the remaining N-1 placeholders verbatim.
    """
    current = getattr(module, "dedup_image_tokens", None)
    if current is None:
        return
    if getattr(current, "_qwen4_vl_dedup_patched", False):
        patched = current
    else:
        original_dedup = getattr(current, "_original_dedup_image_tokens", current)

        @functools.wraps(original_dedup)
        def _wrapped_dedup_image_tokens(prompt_ids, processor):
            if processor is not None and processor.__class__.__name__ == "Qwen4VLProcessor":
                img_id = getattr(processor, "image_token_id", None)
                vid_id = getattr(processor, "video_token_id", None)
                collapse_ids = {int(t) for t in (img_id, vid_id) if t is not None}
                if not collapse_ids or not prompt_ids:
                    return list(prompt_ids) if not isinstance(prompt_ids, list) else prompt_ids
                out = []
                prev = None
                for tok in prompt_ids:
                    tok_i = int(tok)
                    if tok_i in collapse_ids and tok_i == prev:
                        continue
                    out.append(tok)
                    prev = tok_i
                return out
            return original_dedup(prompt_ids, processor)

        _wrapped_dedup_image_tokens._qwen4_vl_dedup_patched = True
        _wrapped_dedup_image_tokens._original_dedup_image_tokens = original_dedup
        module.dedup_image_tokens = _wrapped_dedup_image_tokens
        patched = _wrapped_dedup_image_tokens

    for mod_name in (
        "verl.workers.rollout.utils",
        "verl.workers.rollout.vllm_rollout.vllm_async_server",
        "verl.workers.rollout.trtllm_rollout.trtllm_async_server",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "dedup_image_tokens"):
            reexport_mod.dedup_image_tokens = patched


def patch_verl_qwen4_vl_type2index_module(module) -> None:
    """Register ``qwen4_exp`` and ``qwen4_moe`` vision placeholder token IDs in VeRL VeOmni utils."""
    vl_map = getattr(module, "VL_TYPE2INDEX", None)
    if isinstance(vl_map, dict):
        for model_type in ("qwen4_exp", "qwen4_moe"):
            vl_map.setdefault(model_type, dict(_QWEN4_VL_TOKEN_INDEX))


def patch_verl_qwen4_hf_processor_module(module) -> None:
    """Wrap ``verl.utils.tokenizer.tokenizer.hf_processor`` to bind ``Qwen4VLProcessor``."""
    current = getattr(module, "hf_processor", None)
    if current is None:
        return
    if getattr(current, "_qwen4_vl_processor_patched", False):
        patched = current
    else:
        original_hf_processor = current

        @functools.wraps(original_hf_processor)
        def _wrapped_hf_processor(name_or_path, **kwargs):
            from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
                install_hf_qwen4_moe_bridge,
            )

            install_hf_qwen4_moe_bridge()
            from transformers import AutoConfig, AutoProcessor, PreTrainedTokenizerBase

            try:
                candidate = AutoProcessor.from_pretrained(name_or_path, **kwargs)
                if (
                    not isinstance(candidate, PreTrainedTokenizerBase)
                    and candidate.__class__.__name__ == "Qwen4VLProcessor"
                ):
                    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpModel

                    config = AutoConfig.from_pretrained(name_or_path, **kwargs)
                    candidate.config = config
                    candidate.get_rope_index = types.MethodType(
                        Qwen4ExpModel.get_rope_index, candidate
                    )
                    if hasattr(Qwen4ExpModel, "get_vision_position_ids"):
                        candidate.get_vision_position_ids = types.MethodType(
                            Qwen4ExpModel.get_vision_position_ids, candidate
                        )
                    proc_cls = candidate.__class__
                    if not getattr(proc_cls.__call__, "_qwen4_verl_call_patched", False):
                        orig_proc_call = proc_cls.__call__

                        @functools.wraps(orig_proc_call)
                        def _wrapped_qwen4_proc_call(
                            self,
                            images=None,
                            text=None,
                            videos=None,
                            input_ids=None,
                            **call_kwargs,
                        ):
                            # VeRL's AgentLoopWorker._build_multi_modal_inputs decodes
                            # collapsed token IDs with skip_special_tokens=True just to
                            # obtain pixel_values + image_grid_thw (discarding returned
                            # input_ids/attention_mask). That strips <|image_pad|> /
                            # <|video_pad|>, triggering Qwen4VLProcessor's strict count
                            # check. Recover via Qwen4VLProcessor's anti-injection
                            # input_ids path when text has 0 placeholders for visuals.
                            if input_ids is None and text is not None and (
                                images is not None or videos is not None
                            ):
                                img_list = (
                                    list(images)
                                    if isinstance(images, (list, tuple))
                                    else ([images] if images is not None else [])
                                )
                                vid_list = (
                                    list(videos)
                                    if isinstance(videos, (list, tuple))
                                    else ([videos] if videos is not None else [])
                                )
                                n_img = len(img_list)
                                n_vid = len(vid_list)
                                if n_img > 0 or n_vid > 0:
                                    texts = (
                                        list(text)
                                        if isinstance(text, (list, tuple))
                                        else [text]
                                    )
                                    img_tok = getattr(self, "image_token", "<|image_pad|>")
                                    vid_tok = getattr(self, "video_token", "<|video_pad|>")
                                    has_img_pad = any(
                                        isinstance(t, str) and img_tok in t for t in texts
                                    )
                                    has_vid_pad = any(
                                        isinstance(t, str) and vid_tok in t for t in texts
                                    )
                                    if not has_img_pad and not has_vid_pad:
                                        synth_ids: list[int] = []
                                        if n_img > 0:
                                            synth_ids.extend(
                                                [int(self.image_token_id)] * n_img
                                            )
                                        if n_vid > 0:
                                            synth_ids.extend(
                                                [int(self.video_token_id)] * n_vid
                                            )
                                        return orig_proc_call(
                                            self,
                                            images=images,
                                            text=None,
                                            videos=videos,
                                            input_ids=[synth_ids],
                                            **call_kwargs,
                                        )
                            return orig_proc_call(
                                self,
                                images=images,
                                text=text,
                                videos=videos,
                                input_ids=input_ids,
                                **call_kwargs,
                            )

                        _wrapped_qwen4_proc_call._qwen4_verl_call_patched = True
                        proc_cls.__call__ = _wrapped_qwen4_proc_call
                    return candidate
            except Exception:
                pass
            return original_hf_processor(name_or_path, **kwargs)

        _wrapped_hf_processor._qwen4_vl_processor_patched = True
        _wrapped_hf_processor._original_hf_processor = original_hf_processor
        module.hf_processor = _wrapped_hf_processor
        patched = _wrapped_hf_processor

    for mod_name in (
        "verl.utils.tokenizer",
        "verl.utils",
        "verl.workers.config.model",
    ):
        reexport_mod = sys.modules.get(mod_name)
        if reexport_mod is not None and hasattr(reexport_mod, "hf_processor"):
            reexport_mod.hf_processor = patched


# Module-level bindings preserved for unit-test monkeypatching in Qwen3.8/Qwen4 worker tests.
_vllm_supports_sleep_preserve_parameter_names = vllm_supports_sleep_preserve_parameter_names
_merge_preserve_patterns = merge_preserve_patterns


def _parse_mapping_or_json(raw):
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except Exception:
                return None
            if isinstance(parsed, Mapping):
                return parsed
    return None


def _is_language_model_only(hf_config, engine_kwargs: Mapping) -> bool:
    if bool(engine_kwargs.get("language_model_only")):
        return True
    mm_cfg = _parse_mapping_or_json(engine_kwargs.get("multimodal_config"))
    if mm_cfg is not None and bool(mm_cfg.get("language_model_only")):
        return True
    mm_obj = engine_kwargs.get("multimodal_config")
    if mm_obj is not None and not isinstance(mm_obj, (Mapping, str)) and bool(
        getattr(mm_obj, "language_model_only", False)
    ):
        return True
    return bool(getattr(hf_config, "language_model_only", False))


def _has_ple_layers(hf_config) -> bool:
    text_cfg = getattr(hf_config, "text_config", hf_config)
    ple_layer_ids = getattr(text_cfg, "ple_layer_ids", None)
    if ple_layer_ids is None:
        return True
    return bool(ple_layer_ids)


def _is_ngram_embedding_cpu_offloaded(engine_kwargs: Mapping, hf_config=None) -> bool:
    """Return True iff Qwen4-family PLE ``ngram_embedding`` lives in CPU/UVA RAM.

    UVA-offloaded tensors stay in pinned host memory outside CuMemAllocator
    (surviving sleep(level=2) untouched), yet ``param.is_cpu`` is False on the
    CUDA UVA view. Matching ``ngram_embedding`` with ``sleep_preserve_parameter_names``
    would trigger a redundant host copy on every sleep/wake cycle.
    """
    engram_raw = engine_kwargs.get("engram_config")
    if engram_raw is None:
        add_cfg = _parse_mapping_or_json(engine_kwargs.get("additional_config"))
        if add_cfg is not None:
            engram_raw = add_cfg.get("engram_config")
    if engram_raw is not None:
        engram_map = _parse_mapping_or_json(engram_raw)
        if engram_map is not None and bool(engram_map.get("cpu_offload")):
            return True
        if not isinstance(engram_raw, (Mapping, str)) and bool(
            getattr(engram_raw, "cpu_offload", False)
        ):
            return True

    raw_gb = engine_kwargs.get("cpu_offload_gb")
    try:
        offload_gb = float(raw_gb) if raw_gb is not None else 0.0
    except (TypeError, ValueError):
        offload_gb = 0.0
    if offload_gb <= 0.0:
        return False

    raw_params = engine_kwargs.get("cpu_offload_params")
    if not raw_params:
        return False
    if isinstance(raw_params, str):
        text = raw_params.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                params = [str(item) for item in parsed] if isinstance(parsed, list) else [text]
            except Exception:
                params = [text]
        else:
            params = [p.strip() for p in text.split(",") if p.strip()]
    else:
        try:
            params = [str(item) for item in raw_params]
        except TypeError:
            params = [str(raw_params)]

    param_paths = _ngram_embedding_param_paths(hf_config)
    return any(
        f".{param}." in param_path
        for param_path in param_paths
        for param in params
        if param
    )


def qwen38_sleep_preserve_parameter_names(hf_config, engine_kwargs: Mapping) -> list[str]:
    """Return fnmatch patterns for GPU-resident frozen Qwen4-family parameters.

    Frozen set matches VeOmni ``_is_frozen_param_name`` and FSDP ``frozen``:
    ``visual.*`` (when multimodal) and ``*.ple.*`` (excluding UVA-offloaded
    ``ngram_embedding.weight`` to avoid copying host memory on sleep/wake).
    """
    patterns: list[str] = []
    if not _is_language_model_only(hf_config, engine_kwargs):
        patterns.append("visual.*")
    if _has_ple_layers(hf_config):
        if _is_ngram_embedding_cpu_offloaded(engine_kwargs, hf_config=hf_config):
            patterns.extend(_QWEN38_GPU_PLE_PRESERVE_PATTERNS)
        else:
            patterns.append("*.ple.*")
    return patterns


_qwen38_sleep_preserve_parameter_names = qwen38_sleep_preserve_parameter_names


def _with_final_only_sampling_params(sampling_params):
    """Default ``output_kind`` to ``RequestOutputKind.FINAL_ONLY`` without mutating caller dicts."""
    if not isinstance(sampling_params, Mapping):
        return sampling_params
    if sampling_params.get("output_kind") is not None:
        return sampling_params
    from vllm.sampling_params import RequestOutputKind

    copied = dict(sampling_params)
    copied["output_kind"] = RequestOutputKind.FINAL_ONLY
    return copied


def _is_final_only_sampling_params(sampling_params) -> bool:
    """Return True iff ``sampling_params`` selects ``RequestOutputKind.FINAL_ONLY``."""
    raw = (
        sampling_params.get("output_kind")
        if isinstance(sampling_params, Mapping)
        else getattr(sampling_params, "output_kind", None)
    )
    if raw is None:
        return False
    try:
        from vllm.sampling_params import RequestOutputKind
    except Exception:
        return False
    return raw == RequestOutputKind.FINAL_ONLY


def _patch(module):
    if module.__name__ == "verl.base_config":
        if not hasattr(module.BaseConfig, "__post_init__"):
            module.BaseConfig.__post_init__ = lambda self: None
    elif module.__name__ == "verl.utils.attention_utils":
        def padding_functions():
            from verl.utils.attention_padding_utils import (
                index_first_axis, pad_input, rearrange, unpad_input,
            )
            return index_first_axis, pad_input, rearrange, unpad_input
        module._get_attention_functions = padding_functions
    elif module.__name__ == "verl.utils.tokenizer.tokenizer":
        patch_verl_qwen4_hf_processor_module(module)
    elif module.__name__ == "verl.workers.engine.veomni.utils":
        patch_verl_qwen4_vl_type2index_module(module)
    elif module.__name__ == "verl.workers.rollout.utils":
        patch_verl_qwen4_dedup_image_tokens_module(module)
    elif module.__name__ == "vllm.model_executor.layers.fused_moe.layer":
        if not hasattr(module, "FusedMoE"):
            module.FusedMoE = module.RoutedExperts
    elif module.__name__ == "vllm.model_executor.model_loader.reload.layerwise":
        from invariant_kernel.integrations.vllm.reload_compat import (
            patch_vllm_layerwise_reload_module,
        )

        patch_vllm_layerwise_reload_module(module)
    elif module.__name__ == "vllm.models.qwen4_exp.nvidia.model_state":
        from invariant_kernel.integrations.vllm.gdn_v2_common import (
            patch_qwen4_model_state_runtime_sleep_pool,
        )

        patch_qwen4_model_state_runtime_sleep_pool(module)
    elif module.__name__ == "verl.workers.rollout.vllm_rollout.vllm_async_server":
        patch_verl_qwen4_dedup_image_tokens_module(module)
        cli = module.build_cli_args_from_config
        if not getattr(cli, "_q38_cache_booleans", False):
            def build_cli_args(config):
                args = cli(config)
                # VeRL omits False booleans; vLLM defaults chunking to enabled.
                # Preserve the explicit cache policy through its native parser.
                for key in ("enable_chunked_prefill", "enable_prefix_caching"):
                    if config.get(key) is False:
                        args.append("--no-" + key.replace("_", "-"))
                return args

            build_cli_args._q38_cache_booleans = True
            module.build_cli_args_from_config = build_cli_args
        cls = module.vLLMHttpServer
        preprocess = getattr(cls, "_preprocess_engine_kwargs", None)
        if preprocess is not None and not getattr(
            preprocess, "_q38_invariant_compilation_patched", False
        ):
            def _preprocess_qwen38_compilation(self, engine_kwargs):
                preprocess(self, engine_kwargs)
                hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
                if not is_qwen4_family_config(hf_config):
                    return
                patterns = qwen38_sleep_preserve_parameter_names(hf_config, engine_kwargs)
                if not patterns:
                    self._q38_sleep_level2_preserved = True
                elif _vllm_supports_sleep_preserve_parameter_names():
                    merged = _merge_preserve_patterns(
                        engine_kwargs.get("sleep_preserve_parameter_names"),
                        patterns,
                    )
                    if merged:
                        engine_kwargs["sleep_preserve_parameter_names"] = merged
                    self._q38_sleep_level2_preserved = True
                else:
                    self._q38_sleep_level2_preserved = False

                if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
                    return
                from invariant_kernel.integrations.vllm.compilation import (
                    qwen38_invariant_compilation_config,
                    qwen4_35b_invariant_compilation_config,
                )

                raw = engine_kwargs.get("compilation_config")
                if raw is None:
                    requested = {}
                elif isinstance(raw, str):
                    requested = json.loads(raw)
                elif isinstance(raw, dict):
                    requested = dict(raw)
                elif hasattr(raw, "model_dump"):
                    requested = dict(raw.model_dump())
                elif hasattr(raw, "to_dict"):
                    requested = dict(raw.to_dict())
                else:
                    requested = dict(raw)
                graph_mode = str(
                    requested.get("cudagraph_mode", "FULL_AND_PIECEWISE")
                ).strip()
                compile_cfg_fn = (
                    qwen4_35b_invariant_compilation_config
                    if is_qwen4_35b_config(hf_config)
                    else qwen38_invariant_compilation_config
                )
                engine_kwargs["compilation_config"] = compile_cfg_fn(
                    requested,
                    cudagraph_mode=graph_mode,
                )

            _preprocess_qwen38_compilation._q38_invariant_compilation_patched = True
            _preprocess_qwen38_compilation._original_preprocess_engine_kwargs = preprocess
            cls._preprocess_engine_kwargs = _preprocess_qwen38_compilation

        orig_generate = getattr(cls, "generate", None)
        if orig_generate is not None and not getattr(
            orig_generate, "_q38_final_only_patched", False
        ):
            @functools.wraps(orig_generate)
            async def _generate_final_only(self, *args, **kwargs):
                hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
                is_q38 = is_qwen4_family_config(hf_config)
                effective_sp = (
                    kwargs["sampling_params"]
                    if "sampling_params" in kwargs
                    else (args[1] if len(args) >= 2 else None)
                )
                if is_q38:
                    if "sampling_params" in kwargs:
                        updated = _with_final_only_sampling_params(kwargs["sampling_params"])
                        effective_sp = updated
                        if updated is not kwargs["sampling_params"]:
                            kwargs = dict(kwargs)
                            kwargs["sampling_params"] = updated
                    elif len(args) >= 2:
                        updated = _with_final_only_sampling_params(args[1])
                        effective_sp = updated
                        if updated is not args[1]:
                            args = (args[0], updated, *args[2:])
                request_id = (
                    kwargs.get("request_id")
                    if "request_id" in kwargs
                    else (args[2] if len(args) >= 3 else None)
                )
                if (
                    is_q38
                    and request_id is not None
                    and _is_final_only_sampling_params(effective_sp)
                ):
                    pending = getattr(self, "_q38_final_only_pending_ids", None)
                    if pending is None:
                        pending = set()
                        self._q38_final_only_pending_ids = pending
                    pending.add(request_id)
                    try:
                        return await orig_generate(self, *args, **kwargs)
                    finally:
                        pending.discard(request_id)
                        admitted = getattr(self, "_q38_final_only_admitted_ids", None)
                        if admitted is not None:
                            admitted.discard(request_id)
                return await orig_generate(self, *args, **kwargs)

            _generate_final_only._q38_final_only_patched = True
            _generate_final_only._original_generate = orig_generate
            cls.generate = _generate_final_only

        orig_park = getattr(cls, "_park_until_admitted", None)
        if orig_park is not None and not getattr(
            orig_park, "_q38_final_only_park_patched", False
        ):
            @functools.wraps(orig_park)
            async def _park_until_admitted_final_only(self, *args, **kwargs):
                rid = (
                    kwargs.get("request_id")
                    if "request_id" in kwargs
                    else (args[0] if args else None)
                )
                rejected = await orig_park(self, *args, **kwargs)
                if rejected is None and rid is not None:
                    pending = getattr(self, "_q38_final_only_pending_ids", None)
                    if pending is not None and rid in pending:
                        admitted = getattr(self, "_q38_final_only_admitted_ids", None)
                        if admitted is None:
                            admitted = set()
                            self._q38_final_only_admitted_ids = admitted
                        admitted.add(rid)
                return rejected

            _park_until_admitted_final_only._q38_final_only_park_patched = True
            _park_until_admitted_final_only._original_park_until_admitted = orig_park
            cls._park_until_admitted = _park_until_admitted_final_only

        orig_abort = getattr(cls, "abort_all_requests", None)
        if orig_abort is not None and not getattr(
            orig_abort, "_q38_final_only_abort_patched", False
        ):
            @functools.wraps(orig_abort)
            async def _abort_all_requests_final_only(self, *args, **kwargs):
                hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
                if (
                    not is_qwen4_family_config(hf_config)
                    or getattr(self, "node_rank", 0) != 0
                ):
                    return await orig_abort(self, *args, **kwargs)
                abort_only = kwargs.get(
                    "abort_only", args[2] if len(args) >= 3 else False
                )
                if abort_only:
                    return await orig_abort(self, *args, **kwargs)
                reject_request = kwargs.get(
                    "reject_request", args[1] if len(args) >= 2 else False
                )
                self._submission_paused = True
                self._rejecting = reject_request
                resume_event = getattr(self, "_resume_event", None)
                if resume_event is not None:
                    resume_event.clear()
                admitted_ids = getattr(self, "_q38_final_only_admitted_ids", None)
                output_processor = getattr(
                    getattr(self, "engine", None), "output_processor", None
                )
                external_req_ids = getattr(output_processor, "external_req_ids", None)
                request_states = getattr(output_processor, "request_states", None)

                def _is_landed(rid: str) -> bool:
                    # vLLM 0.32 randomizes internal request_states keys and maps
                    # external_req_id -> [internal_id] via defaultdict(list); use .get().
                    if external_req_ids is not None and bool(external_req_ids.get(rid)):
                        return True
                    return request_states is not None and rid in request_states

                if admitted_ids and (
                    external_req_ids is not None or request_states is not None
                ):
                    deadline = time.monotonic() + 60.0
                    while any(not _is_landed(rid) for rid in list(admitted_ids)):
                        if time.monotonic() > deadline:
                            break
                        await asyncio.sleep(0.005)
                    landed = min(
                        sum(1 for rid in list(admitted_ids) if _is_landed(rid)),
                        max(0, int(getattr(self, "_admitting", 0))),
                    )
                    if landed > 0:
                        self._admitting -= landed
                        try:
                            return await orig_abort(self, *args, **kwargs)
                        finally:
                            self._admitting += landed
                return await orig_abort(self, *args, **kwargs)

            _abort_all_requests_final_only._q38_final_only_abort_patched = True
            _abort_all_requests_final_only._original_abort_all_requests = orig_abort
            cls.abort_all_requests = _abort_all_requests_final_only

        orig_resolve_sleep = getattr(cls, "_resolve_sleep_level", None)
        if orig_resolve_sleep is not None and not getattr(
            orig_resolve_sleep, "_q38_preserve_frozen", False
        ):
            @functools.wraps(orig_resolve_sleep)
            def _resolve_sleep_level_q38(self) -> int:
                hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
                if is_qwen4_family_config(hf_config) and not getattr(
                    self, "_q38_sleep_level2_preserved", False
                ):
                    return 1
                return orig_resolve_sleep(self)

            _resolve_sleep_level_q38._q38_preserve_frozen = True
            _resolve_sleep_level_q38._original_resolve_sleep_level = orig_resolve_sleep
            cls._resolve_sleep_level = _resolve_sleep_level_q38

        original = getattr(cls, "_sleep_hybrid", None)
        if original is None or getattr(original, "_q38_preserve_frozen", False):
            return

        async def sleep_hybrid(self):
            hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
            if (
                not is_qwen4_family_config(hf_config)
                or getattr(self, "_q38_sleep_level2_preserved", False)
            ):
                return await original(self)
            engine_sleep = getattr(self, "_engine_sleep", None)
            if callable(engine_sleep):
                await engine_sleep(level=1)
            else:
                await self.engine.sleep(level=1)
            await self.engine.reset_encoder_cache()

        sleep_hybrid._q38_preserve_frozen = True
        sleep_hybrid._original_sleep_hybrid = original
        cls._sleep_hybrid = sleep_hybrid


class _Loader(importlib.abc.Loader):
    def __init__(self, wrapped):
        self.wrapped = wrapped

    def create_module(self, spec):
        return self.wrapped.create_module(spec)

    def exec_module(self, module):
        self.wrapped.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def setup_worker():
    """Ray worker_process_setup_hook: never import a framework here."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _Finder())
    for name in _TARGETS:
        module = sys.modules.get(name)
        if module is not None and not getattr(module.__spec__, "_initializing", False):
            _patch(module)


def __getattr__(name):
    if name != "Qwen38WorkerExtension":
        raise AttributeError(name)
    setup_worker()
    from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
    return vLLMColocateWorkerExtension
