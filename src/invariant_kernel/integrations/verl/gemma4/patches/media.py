# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma4 multimodal processor and media loading patches for veRL."""


from invariant_kernel.integrations.verl.gemma4.patches.common import *  # noqa: F403

def _load_repo_video_sampling_module():
    import importlib.util
    import sys
    from pathlib import Path

    module_name = "_gemma4_verl_video_sampling"
    module = sys.modules.get(module_name)
    if module is not None:
        return module

    module_path = Path(__file__).resolve().parents[1] / "verl_video_sampling.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load video sampling helpers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

def _get_video_sampling_helpers():
    try:
        from invariant_kernel.integrations.verl.gemma4.verl_video_sampling import compute_fps_sample_indices, parse_optional_float

        return compute_fps_sample_indices, parse_optional_float
    except ModuleNotFoundError:
        module = _load_repo_video_sampling_module()
        return module.compute_fps_sample_indices, module.parse_optional_float

def _patch_gemma4_video_processor_for_variable_frames(processor) -> None:
    if not _is_gemma4_processor(processor):
        return

    video_processor = getattr(processor, "video_processor", None)
    if video_processor is None:
        return

    from invariant_kernel.integrations.transformers.gemma4.processor_media import patch_video_processor_for_variable_frames

    patch_video_processor_for_variable_frames(video_processor)

def _collate_gemma4_verl_mm_values(key: str, values):
    import torch

    if key in _GEMMA4_VIDEO_KEYS and all(isinstance(value, torch.Tensor) for value in values):
        if not values:
            raise ValueError(f"Empty multimodal tensor list for key={key!r}")
        if all(value.dim() >= 2 and value.size(0) == 1 for value in values):
            return torch.cat(values, dim=1)

        frame_counts = {int(value.size(1)) for value in values if value.dim() >= 2}
        if len(frame_counts) > 1:
            raise ValueError(
                f"Cannot collate variable-frame Gemma4 video tensors for key={key!r} "
                "unless each sample is collapsed to a single pseudo-video."
            )
        return torch.cat(values, dim=0)

    if key == "num_soft_tokens_per_video":
        if all(isinstance(value, torch.Tensor) for value in values):
            return torch.cat([value.reshape(-1) for value in values], dim=0)
        flattened = []
        for value in values:
            if isinstance(value, torch.Tensor):
                flattened.extend(value.reshape(-1).tolist())
            elif isinstance(value, (list, tuple)):
                flattened.extend(value)
            else:
                flattened.append(value)
        return flattened

    return torch.cat(values, dim=0)


def _extract_multi_modal_inputs_with_gemma4_video_collation(batch_data, indices=None):
    from tensordict.tensorclass import NonTensorData

    multi_modal_inputs = {}
    multi_modal_inputs_collected = {}
    has_image_bound = False

    selected_batch_data = batch_data
    if indices is not None:
        selected_batch_data = [batch_data[i] for i in indices if i < len(batch_data)]

    for inputs in selected_batch_data:
        inputs = inputs.data if isinstance(inputs, NonTensorData) else inputs
        if inputs is None:
            continue
        if "image_bound" in inputs:
            has_image_bound = True
        for key, value in inputs.items():
            if value is None or key == "mm_token_type_ids":
                continue
            multi_modal_inputs_collected.setdefault(key, []).append(value)

    for key, values in multi_modal_inputs_collected.items():
        if has_image_bound:
            multi_modal_inputs[key] = values
        else:
            multi_modal_inputs[key] = _collate_gemma4_verl_mm_values(key, values)

    return multi_modal_inputs

def _is_missing_qwen_vl_utils(error: Exception) -> bool:
    return isinstance(error, ModuleNotFoundError) and error.name == "qwen_vl_utils"

def _load_image_without_qwen_vl_utils(image):
    from io import BytesIO
    from pathlib import Path
    from urllib.parse import urlparse

    from PIL import Image

    try:
        if isinstance(image, Image.Image):
            result = image.convert("RGB")
            return result

        if not isinstance(image, dict):
            raise TypeError(f"image must be a dict or PIL.Image, got {type(image).__name__}")

        if "bytes" in image:
            result = Image.open(BytesIO(image["bytes"])).convert("RGB")
            return result

        source = image.get("image") or image.get("path") or image.get("url")
        if not isinstance(source, str) or not source:
            raise ValueError(f"Could not resolve image source from {image!r}")

        source_is_file_uri = int(source.startswith("file://"))
        if source.startswith("file://"):
            source = urlparse(source).path
        result = Image.open(Path(source).expanduser()).convert("RGB")
        return result
    except Exception:
        raise

def _load_video_frame_without_qwen_vl_utils(frame):
    from pathlib import Path
    from urllib.parse import urlparse

    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, dict):
        return _load_image_without_qwen_vl_utils(frame)
    if isinstance(frame, str):
        source = frame
        if source.startswith("file://"):
            source = urlparse(source).path
        return Image.open(Path(source).expanduser()).convert("RGB")
    raise TypeError(f"video frame must be a path, dict, or PIL.Image, got {type(frame).__name__}")

def _load_video_without_qwen_vl_utils(video):
    from pathlib import Path
    from urllib.parse import urlparse

    compute_fps_sample_indices, parse_optional_float = _get_video_sampling_helpers()

    source_is_list = 0
    source_is_dir = 0
    source_is_file = 0
    try:
        if not isinstance(video, dict):
            raise TypeError(f"video must be a dict, got {type(video).__name__}")

        source = video.get("video") or video.get("path") or video.get("url")
        if source is None:
            raise ValueError(f"Could not resolve video source from {video!r}")

        source_fps = (
            parse_optional_float(video.get("source_fps") or video.get("metadata_fps") or video.get("fps")) or 1.0
        )
        sample_fps = parse_optional_float(video.get("sample_fps"))
        if sample_fps is None:
            sample_fps = 1.0
        metadata = None

        if isinstance(source, list):
            source_is_list = 1
            frames = [_load_video_frame_without_qwen_vl_utils(frame) for frame in source]
        elif isinstance(source, str):
            local_source = source
            if local_source.startswith("file://"):
                local_source = urlparse(local_source).path
            path = Path(local_source).expanduser()
            if path.is_dir():
                source_is_dir = 1
                frames = [
                    _load_video_frame_without_qwen_vl_utils(frame_path)
                    for frame_path in sorted(path.iterdir())
                    if frame_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                ]
            else:
                source_is_file = 1
                frames, metadata = _decode_video_without_qwen_vl_utils(
                    source,
                    sample_fps=sample_fps,
                    source_fps_hint=source_fps,
                )
        else:
            raise TypeError(f"Unsupported video source type: {type(source).__name__}")

        if not frames:
            raise ValueError(f"Video source produced no frames: {source!r}")

        loaded_frame_count = len(frames)
        width, height = frames[0].size

        if metadata is None:
            source_total_frames = int(video.get("total_num_frames") or len(frames))
            source_total_frames = len(frames) if source_total_frames <= 0 else source_total_frames
            source_indices = video.get("frames_indices") or list(range(len(frames)))
            local_indices = compute_fps_sample_indices(
                num_frames=len(frames),
                source_total_frames=source_total_frames,
                source_fps=source_fps,
                sample_fps=sample_fps,
            )
            if len(local_indices) < len(frames):
                frames = [frames[index] for index in local_indices]
                frame_indices = [source_indices[index] for index in local_indices]
            else:
                frame_indices = list(source_indices)
            metadata = {
                "total_num_frames": source_total_frames,
                "fps": source_fps,
                "width": int(video.get("width") or width),
                "height": int(video.get("height") or height),
                "duration": float(video.get("duration") or (source_total_frames / source_fps)),
                "frames_indices": frame_indices,
                "video_backend": video.get("video_backend") or "local_frames",
            }
        else:
            source_total_frames = int(metadata["total_num_frames"])
            source_fps = float(metadata["fps"])
            loaded_frame_count = len(frames)
        return frames, metadata
    except Exception:
        raise

def _decode_video_without_qwen_vl_utils(
    source: str,
    sample_fps: float | None = None,
    source_fps_hint: float | None = None,
):
    from pathlib import Path
    from urllib.parse import urlparse

    from transformers import utils as transformers_utils
    from transformers.video_utils import load_video
    compute_fps_sample_indices, _ = _get_video_sampling_helpers()

    local_source = source
    if local_source.startswith("file://"):
        local_source = urlparse(local_source).path
    local_source = str(Path(local_source).expanduser())

    def sample_indices_fn(metadata, **_kwargs):
        total_num_frames = _metadata_int(metadata, "total_num_frames", default=0) or 0
        source_fps = _metadata_float(metadata, "fps", default=source_fps_hint or 1.0) or 1.0
        return compute_fps_sample_indices(
            num_frames=total_num_frames,
            source_total_frames=total_num_frames,
            source_fps=source_fps,
            sample_fps=sample_fps,
        )

    backends = [
        ("torchcodec", transformers_utils.is_torchcodec_available),
        ("decord", transformers_utils.is_decord_available),
        ("pyav", transformers_utils.is_av_available),
        ("torchvision", transformers_utils.is_torchvision_available),
    ]
    last_error = None
    attempted = 0
    for backend, is_available in backends:
        if not is_available():
            continue
        attempted += 1
        try:
            frames, metadata = load_video(local_source, backend=backend, sample_indices_fn=sample_indices_fn)
            pil_frames = [_coerce_video_frame_to_pil(frame) for frame in frames]
            total_num_frames = _metadata_int(metadata, "total_num_frames", default=len(pil_frames)) or len(pil_frames)
            fps = _metadata_float(metadata, "fps", default=source_fps_hint or 1.0) or 1.0
            frame_indices = _metadata_indices(metadata)
            if frame_indices is None:
                frame_indices = sample_indices_fn(metadata)
            metadata_dict = {
                "total_num_frames": total_num_frames,
                "fps": fps,
                "width": _metadata_int(metadata, "width", default=pil_frames[0].size[0]) if pil_frames else None,
                "height": _metadata_int(metadata, "height", default=pil_frames[0].size[1]) if pil_frames else None,
                "duration": _metadata_float(metadata, "duration", default=total_num_frames / fps),
                "frames_indices": frame_indices,
                "video_backend": _metadata_value(metadata, "video_backend", backend),
            }
            return pil_frames, metadata_dict
        except Exception as error:
            last_error = error

    raise RuntimeError(f"Could not decode local video {source!r}") from last_error

def _extract_gemma4_vision_info_from_messages(messages):
    images = []
    videos = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type is None:
                if "video" in item or any(key in item for key in ("total_num_frames", "sample_fps", "metadata_fps")):
                    item_type = "video"
                elif any(key in item for key in ("image", "path", "url")):
                    item_type = "image"
            if item_type == "image":
                images.append(_load_image_without_qwen_vl_utils(item))
            elif item_type == "video":
                videos.append(_load_video_without_qwen_vl_utils(item))
    return images or None, videos or None

def _coerce_video_frame_to_pil(frame):
    import numpy as np
    import torch
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, torch.Tensor):
        if frame.ndim == 3 and frame.shape[0] in {1, 3, 4}:
            frame = frame.permute(1, 2, 0)
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=-1)
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    return Image.fromarray(frame).convert("RGB")

def _patch_verl_image_loading_fallback() -> None:
    from verl.utils.dataset import rl_dataset, vision_utils

    if not getattr(vision_utils.process_image, "_gemma4_image_fallback_patched", False):
        original_process_image = vision_utils.process_image

        def _wrapped_process_image(image, image_patch_size=14):
            fallback_used = 0
            try:
                result = original_process_image(image, image_patch_size=image_patch_size)
            except ModuleNotFoundError as error:
                if not _is_missing_qwen_vl_utils(error):
                    raise
                fallback_used = 1
                result = _load_image_without_qwen_vl_utils(image)
            return result

        _wrapped_process_image._gemma4_image_fallback_patched = True
        _wrapped_process_image._original_process_image = original_process_image
        vision_utils.process_image = _wrapped_process_image

    if not getattr(vision_utils.process_video, "_gemma4_video_fallback_patched", False):
        original_process_video = vision_utils.process_video

        def _wrapped_process_video(
            video,
            image_patch_size=14,
            nframes=None,
            fps=None,
            fps_min_frames=None,
            fps_max_frames=None,
            return_video_sample_fps=False,
            return_video_metadata=False,
        ):
            fallback_used = 0
            try:
                result = original_process_video(
                    video,
                    image_patch_size=image_patch_size,
                    nframes=nframes,
                    fps=fps,
                    fps_min_frames=fps_min_frames,
                    fps_max_frames=fps_max_frames,
                    return_video_sample_fps=return_video_sample_fps,
                    return_video_metadata=return_video_metadata,
                )
            except ModuleNotFoundError as error:
                if not _is_missing_qwen_vl_utils(error):
                    raise
                fallback_used = 1

            if fallback_used:
                frames, metadata = _load_video_without_qwen_vl_utils(video)
                if return_video_metadata:
                    result = (frames, metadata)
                elif return_video_sample_fps:
                    result = (frames, metadata["fps"])
                else:
                    result = frames
            return result

        _wrapped_process_video._gemma4_video_fallback_patched = True
        _wrapped_process_video._original_process_video = original_process_video
        vision_utils.process_video = _wrapped_process_video

    dataset_cls = rl_dataset.RLHFDataset
    if not getattr(dataset_cls.process_vision_info, "_gemma4_image_fallback_patched", False):
        original_process_vision_info = dataset_cls.process_vision_info

        async def _wrapped_process_vision_info(cls, messages, image_patch_size, config):
            fallback_used = 0
            try:
                images, videos = await original_process_vision_info(messages, image_patch_size, config)
            except ModuleNotFoundError as error:
                if not _is_missing_qwen_vl_utils(error):
                    raise
                fallback_used = 1

                images = []
                videos = []
                for message in messages:
                    content = message.get("content") if isinstance(message, dict) else None
                    if not isinstance(content, list):
                        continue
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        if item.get("type") == "image":
                            images.append(_load_image_without_qwen_vl_utils(item))
                        elif item.get("type") == "video":
                            videos.append(_load_video_without_qwen_vl_utils(item))

            if fallback_used:
                videos = videos or None
                images = images or None
            return images, videos

        _wrapped_process_vision_info._gemma4_image_fallback_patched = True
        _wrapped_process_vision_info._original_process_vision_info = original_process_vision_info
        dataset_cls.process_vision_info = classmethod(_wrapped_process_vision_info)

def _patch_verl_gemma4_processor_support() -> None:
    """Teach veRL's processor helper and agent postprocess about Gemma4.

    Upstream veRL currently treats unknown ProcessorMixin classes as unsupported
    and assumes Qwen-style 3D rope position helpers for multimodal processors.
    Gemma4's Transformers processor already returns the model-specific image /
    video tensors; for the text decoder we keep simple 1D position ids (causal
    text attention).
    """

    from transformers import AutoConfig, AutoProcessor, PreTrainedTokenizerBase
    from verl import utils as verl_utils
    from verl.utils import tokenizer as tokenizer_utils

    patched_hf_processor = tokenizer_utils.hf_processor
    if not getattr(patched_hf_processor, "_gemma4_processor_patched", False):
        original_hf_processor = patched_hf_processor

        def _wrapped_hf_processor(name_or_path, **kwargs):
            try:
                candidate = AutoProcessor.from_pretrained(name_or_path, **kwargs)
                if _is_gemma4_processor(candidate) and not isinstance(candidate, PreTrainedTokenizerBase):
                    candidate.config = AutoConfig.from_pretrained(name_or_path, **kwargs)
                    _patch_gemma4_video_processor_for_variable_frames(candidate)
                    return candidate
            except Exception:
                pass

            return original_hf_processor(name_or_path, **kwargs)

        _wrapped_hf_processor._gemma4_processor_patched = True
        _wrapped_hf_processor._original_hf_processor = original_hf_processor
        patched_hf_processor = _wrapped_hf_processor
        tokenizer_utils.hf_processor = patched_hf_processor

    verl_utils.hf_processor = patched_hf_processor

    from verl.workers.config import model as model_config

    model_config.hf_processor = patched_hf_processor

    from verl.experimental.agent_loop import agent_loop
    from verl.utils.model import compute_position_id_with_mask

    agent_loop_base_cls = agent_loop.AgentLoopBase
    agent_loop_cls = agent_loop.AgentLoopWorker

    if not getattr(agent_loop_base_cls.process_vision_info, "_gemma4_process_vision_info_patched", False):
        original_process_vision_info = agent_loop_base_cls.process_vision_info

        async def _wrapped_agent_loop_process_vision_info(self, messages):
            if not _is_gemma4_processor(getattr(self, "processor", None)):
                return await original_process_vision_info(self, messages)

            images, videos = _extract_gemma4_vision_info_from_messages(messages)
            multi_modal_data = {}
            if images is not None:
                multi_modal_data["images"] = images
            if videos is not None:
                multi_modal_data["videos"] = videos
            return multi_modal_data

        _wrapped_agent_loop_process_vision_info._gemma4_process_vision_info_patched = True
        _wrapped_agent_loop_process_vision_info._original_process_vision_info = original_process_vision_info
        agent_loop_base_cls.process_vision_info = _wrapped_agent_loop_process_vision_info

    if not getattr(agent_loop_cls._compute_position_ids, "_gemma4_position_patched", False):
        original_compute_position_ids = agent_loop_cls._compute_position_ids

        def _wrapped_compute_position_ids(self, input_ids, attention_mask, multi_modal_inputs, mm_processor_kwargs=None):
            if _is_gemma4_processor(getattr(self, "processor", None)):
                return compute_position_id_with_mask(attention_mask)
            return original_compute_position_ids(self, input_ids, attention_mask, multi_modal_inputs, mm_processor_kwargs)

        _wrapped_compute_position_ids._gemma4_position_patched = True
        _wrapped_compute_position_ids._original_compute_position_ids = original_compute_position_ids
        agent_loop_cls._compute_position_ids = _wrapped_compute_position_ids

    if not getattr(agent_loop_cls._compute_multi_modal_inputs, "_gemma4_mm_inputs_patched", False):
        original_compute_multi_modal_inputs = agent_loop_cls._compute_multi_modal_inputs

        def _wrapped_compute_multi_modal_inputs(self, output, input_ids):
            processor = getattr(self, "processor", None)
            if not _is_gemma4_processor(processor):
                return original_compute_multi_modal_inputs(self, output, input_ids)
            _patch_gemma4_video_processor_for_variable_frames(processor)

            multi_modal_data = output.multi_modal_data or {}
            images = multi_modal_data.get("images") or None
            videos = multi_modal_data.get("videos") or None
            if images is None and videos is None:
                return {}

            raw_prompt = output.extra_fields.get("raw_prompt")
            if raw_prompt is not None:
                apply_chat_template_kwargs = getattr(self, "apply_chat_template_kwargs", None)
                if apply_chat_template_kwargs is None:
                    data_config = getattr(getattr(self, "config", None), "data", None)
                    apply_chat_template_kwargs = (
                        data_config.get("apply_chat_template_kwargs", {}) if data_config else {}
                    )

                raw_prompt_text = processor.apply_chat_template(
                    raw_prompt,
                    add_generation_prompt=True,
                    tokenize=False,
                    **apply_chat_template_kwargs,
                )
            else:
                # VeRL 0.9.1 AgentLoopWorker no longer populates output.extra_fields["raw_prompt"],
                # and its default path decodes input_ids with skip_special_tokens=True which strips
                # Gemma 4's special <|image|>/<|video|> tokens. Synthesize exact placeholder tokens
                # because input_ids/attention_mask/mm_token_type_ids are popped immediately below.
                placeholders: list[str] = []
                if images is not None:
                    image_token = getattr(processor, "image_token", "<|image|>")
                    placeholders.extend([image_token] * len(images))
                if videos is not None:
                    video_token = getattr(processor, "video_token", "<|video|>")
                    placeholders.extend([video_token] * len(videos))
                raw_prompt_text = " ".join(placeholders)
            if videos is not None:
                videos, video_metadata = zip(*videos, strict=False)
                videos, video_metadata = list(videos), list(video_metadata)
            else:
                video_metadata = None

            model_inputs = processor(
                text=[raw_prompt_text],
                images=images,
                videos=videos,
                video_metadata=video_metadata,
                return_tensors="pt",
                do_sample_frames=False,
            )
            model_inputs.pop("input_ids", None)
            model_inputs.pop("attention_mask", None)
            model_inputs.pop("mm_token_type_ids", None)

            return dict(model_inputs.convert_to_tensors("pt"))

        _wrapped_compute_multi_modal_inputs._gemma4_mm_inputs_patched = True
        _wrapped_compute_multi_modal_inputs._original_compute_multi_modal_inputs = original_compute_multi_modal_inputs
        agent_loop_cls._compute_multi_modal_inputs = _wrapped_compute_multi_modal_inputs

def _patch_verl_extract_multi_modal_inputs() -> None:
    from verl.utils import model as model_utils
    from verl.workers.engine.fsdp import transformer_impl

    if getattr(model_utils.extract_multi_modal_inputs, "_gemma4_video_collation_patched", False):
        return

    _extract_multi_modal_inputs_with_gemma4_video_collation._gemma4_video_collation_patched = True
    _extract_multi_modal_inputs_with_gemma4_video_collation._original_extract_multi_modal_inputs = (
        model_utils.extract_multi_modal_inputs
    )
    model_utils.extract_multi_modal_inputs = _extract_multi_modal_inputs_with_gemma4_video_collation
    transformer_impl.extract_multi_modal_inputs = _extract_multi_modal_inputs_with_gemma4_video_collation

__all__ = [name for name in globals() if name.startswith("_") and not name.startswith("__")]
