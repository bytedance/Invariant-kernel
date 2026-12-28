# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Training-side adapter for the vLLM Gemma 4 vision operator contract.

The target checkpoint uses the same Transformers vision module structure in
HF and vLLM, but vLLM changes the operator arithmetic: normalized pixels stay
in FP32 until the patch embedder casts immediately before its input projection,
linears use the batch-invariant persistent matmul, and frozen vision attention
uses the shared fixed-split FA4 provider. This adapter preserves the HF
Parameters and state-dict while reusing those vLLM operators.

The vision tower must be frozen.  ``embed_vision`` may remain trainable: its
vLLM forward is wrapped with the standard mathematical linear backward.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
from contextlib import contextmanager
import inspect
from threading import RLock
from types import MethodType
from typing import Any

import torch

GEMMA4_VISION_LINEAR_COUNT = 191
# The concrete graph contains 189 norms in the frozen ViT plus the
# weightless pre-projection norm in ``embed_vision``.  The latter is part of
# the complete vision operator: leaving it on native HF arithmetic breaks the
# model edge even when the entire tower is exact.
GEMMA4_VISION_RMS_NORM_COUNT = 190
GEMMA4_VISION_ROTARY_COUNT = 1

_VISION_DISPATCH_LOCK = RLock()


def _load_vllm_vision_api():
    from invariant_kernel.kernels.common import training_vision as batch_invariant

    return batch_invariant


class _VllmVisionLinear(torch.autograd.Function):
    """vLLM persistent-linear forward with standard linear dgrad/wgrad."""

    @staticmethod
    def forward(ctx: Any, hidden_states, weight, bias):
        batch_invariant = _load_vllm_vision_api()
        input_shape = hidden_states.shape
        input_2d = hidden_states.reshape(-1, input_shape[-1]).contiguous()
        forward_weight = weight.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        ).contiguous()
        forward_bias = (
            bias.to(device=hidden_states.device, dtype=hidden_states.dtype)
            if bias is not None
            else None
        )
        output = batch_invariant.linear_batch_invariant(
            input_2d,
            forward_weight,
            forward_bias,
        )
        saved_bias = (
            bias
            if bias is not None
            else torch.empty(0, device=weight.device, dtype=weight.dtype)
        )
        ctx.save_for_backward(input_2d, weight, saved_bias)
        ctx.input_shape = input_shape
        ctx.has_bias = bias is not None
        return output.view(*input_shape[:-1], output.shape[-1])

    @staticmethod
    def backward(ctx: Any, grad_output):
        input_2d, weight, _bias = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        forward_weight = weight.to(
            device=input_2d.device,
            dtype=input_2d.dtype,
        ).contiguous()

        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.mm(grad_2d, forward_weight).view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(grad_2d.transpose(0, 1), input_2d)
            grad_weight = grad_weight.to(input_2d.dtype).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_2d.sum(0).to(input_2d.dtype).to(_bias.dtype)
        return grad_input, grad_weight, grad_bias


def _vllm_vision_linear_forward(self, hidden_states):
    return _VllmVisionLinear.apply(
        hidden_states,
        self.weight,
        self.bias,
    )


def _vllm_vision_rms_norm_forward(self, hidden_states):
    batch_invariant = _load_vllm_vision_api()
    eps = getattr(self, "eps", None)
    if eps is None:
        eps = getattr(self, "variance_epsilon", 1e-6)
    eps_f = float(eps)
    identity_weight = getattr(
        self,
        "_gemma4_vllm_identity_weight",
        None,
    )
    if identity_weight is not None:
        # ``embed_vision`` uses vLLM's complete weightless RMSNorm operator,
        # whose fixed-block Triton reduction is not byte-identical to spelling
        # the same formula as mean_dim + pow.  Reuse that exact operator.  The
        # identity scale is a non-persistent buffer so FSDP/device lifecycle
        # moves it without turning it into checkpoint or optimizer state.
        return batch_invariant.rms_norm_batch_invariant(
            hidden_states,
            identity_weight,
            eps_f,
        )
    hidden_states_fp32 = hidden_states.float()
    mean_squared = batch_invariant.mean_dim(
        hidden_states_fp32.pow(2),
        dim=-1,
        keepdim=True,
    ) + eps_f
    output = hidden_states_fp32 * torch.pow(mean_squared, -0.5)
    if self.with_scale:
        output = output * self.weight.float()
    return output.to(hidden_states.dtype)


def _restore_vision_rotary_fp32_buffers(module: torch.nn.Module) -> None:
    """Rebuild non-persistent ViT RoPE state without a lossy dtype round-trip.

    Gemma4VisionRotaryEmbedding deliberately evaluates frequencies in FP32.
    A whole-model ``to(dtype=torch.bfloat16)`` also casts its non-persistent
    ``inv_freq`` buffers, however, and the forward's later ``.float()`` cannot
    recover those discarded bits.  Recompute from the concrete checkpoint
    config instead of merely upcasting the already-rounded buffer.
    """
    inv_freq = getattr(module, "inv_freq", None)
    compute = getattr(module, "compute_axial_rope_parameters", None)
    if not callable(compute):
        compute = getattr(module, "compute_default_rope_parameters", None)
    config = getattr(module, "config", None)
    if not isinstance(inv_freq, torch.Tensor) or not callable(compute) or config is None:
        raise RuntimeError(
            "Gemma 4 vision rotary module does not expose the qualified "
            "inv_freq/config reconstruction contract"
        )
    # Match official Transformers construction exactly: initialize the source
    # constants on CPU/FP32, then transfer them to the execution device.
    # Evaluating the exponentiation directly on CUDA changes some FP32 bits,
    # and transformers >= 5.19's compute_axial_rope_parameters calls
    # torch.arange(...) without an explicit device=, so an active CUDA default
    # device (as in vLLM model construction) would otherwise compute on CUDA.
    target_device = inv_freq.device
    with torch.device("cpu"):
        canonical, attention_scaling = compute(config, device=torch.device("cpu"))
    module.inv_freq = canonical.float().to(device=target_device)
    module.original_inv_freq = module.inv_freq.clone()
    module.attention_scaling = attention_scaling


def restore_gemma4_vision_rotary_fp32_buffers(vision_tower: torch.nn.Module) -> int:
    """Restore canonical CPU/FP32 vision RoPE buffers on all ViT rotary modules."""
    rotaries = [
        module
        for module in vision_tower.modules()
        if module.__class__.__name__ == "Gemma4VisionRotaryEmbedding"
    ]
    for module in rotaries:
        _restore_vision_rotary_fp32_buffers(module)
    return len(rotaries)


def _vision_rotary_fp32_apply(self, fn, recurse=True):
    """Preserve FP32 RoPE buffers across FSDP/device/dtype lifecycle moves."""
    result = self._gemma4_original_apply(fn, recurse=recurse)
    _restore_vision_rotary_fp32_buffers(self)
    return result


@contextmanager
def _scoped_vllm_vision_dispatch():
    """Install vLLM's SDPA dependencies only while the frozen tower runs."""
    batch_invariant = _load_vllm_vision_api()
    with _VISION_DISPATCH_LOCK:
        library = torch.library.Library("aten", "IMPL")
        original_bmm = torch.bmm
        original_fp16_reduction = (
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        )
        original_bf16_reduction = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        original_blas = torch.backends.cuda.preferred_blas_library()
        original_cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
        try:
            library.impl(
                "aten::_log_softmax",
                batch_invariant._log_softmax_batch_invariant,
                "CUDA",
            )
            library.impl(
                "aten::softmax",
                batch_invariant.softmax_batch_invariant,
                "CUDA",
            )
            library.impl(
                "aten::_softmax",
                batch_invariant.softmax_batch_invariant,
                "CUDA",
            )
            library.impl(
                "aten::mean.dim",
                batch_invariant.mean_batch_invariant,
                "CUDA",
            )
            library.impl(
                "aten::bmm",
                batch_invariant.bmm_batch_invariant,
                "CUDA",
                allow_override=True,
            )
            torch.bmm = batch_invariant.bmm_batch_invariant
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                False,
                False,
            )
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                False,
                False,
            )
            torch.backends.cuda.preferred_blas_library(backend="cublaslt")
            # The qualified vLLM vision route disables cuDNN SDPA before the
            # tower runs.  Importing its in-tree provider used to establish
            # that state as an implicit process-wide side effect.  Preserve
            # the same SDPA arithmetic explicitly and locally now that the
            # public training operator owns an extracted provider.
            torch.backends.cuda.enable_cudnn_sdp(False)
            yield
        finally:
            torch.bmm = original_bmm
            library._destroy()
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                original_fp16_reduction
            )
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                original_bf16_reduction
            )
            torch.backends.cuda.preferred_blas_library(backend=original_blas)
            torch.backends.cuda.enable_cudnn_sdp(original_cudnn_sdp)


@contextmanager
def _one_vision_gather(tower):
    """Gather each FSDP unit of the tower at most once for one feature call.

    The frontend below runs the tower once per image (per frame chunk for
    video), and native FSDP reshards a unit after every forward. Each call
    then costs one all-gather per unit per image, so ranks whose micro-batches
    hold different image counts issue different collective sequences and
    pair all-gathers of unrelated parameters. Keep the units gathered across
    the loop and reshard once at the end, as native FSDP does after the
    single tower forward of the unwrapped model. Units an enclosing scope
    already keeps gathered (``vision_graph_scope``) are left to that scope.
    """
    from torch.distributed.fsdp import FSDPModule

    held = []
    try:
        for module in tower.modules():
            if not isinstance(module, FSDPModule):
                continue
            state = module._get_fsdp_state()
            groups = [(group, group.post_forward_mesh_info) for group in state._fsdp_param_groups]
            if not any(mesh_info is not None for _, mesh_info in groups):
                continue
            held.append((module, state, state._auto_reshard_after_forward, groups))
            module.set_reshard_after_forward(False, recurse=False)
        yield
    finally:
        for module, state, auto_reshard, groups in reversed(held):
            module.reshard()
            state._auto_reshard_after_forward = auto_reshard
            for group, mesh_info in groups:
                group.post_forward_mesh_info = mesh_info


def _is_valid_pooler_output(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    return isinstance(value, tuple) and all(isinstance(item, torch.Tensor) for item in value)


def _combine_pooler_outputs(outputs: list[Any]) -> Any:
    first = outputs[0].pooler_output
    if isinstance(first, torch.Tensor):
        return torch.cat([output.pooler_output for output in outputs], dim=0)
    return tuple(item for output in outputs for item in output.pooler_output)


def _scoped_get_image_features(
    self,
    pixel_values,
    image_position_ids=None,
    **kwargs,
):
    with _scoped_vllm_vision_dispatch(), _one_vision_gather(self.vision_tower):
        # Transformers' pooler explicitly converts its matmul operands to
        # FP32, but an enclosing FSDP BF16 autocast scope silently casts that
        # matmul back to BF16. vLLM executes the intended FP32 pooler. Disable
        # only the ambient autocast policy here; individual qualified linears
        # still select their execution dtype from their concrete inputs.
        with torch.autocast(device_type=pixel_values.device.type, enabled=False):
            if pixel_values.shape[0] == 1:
                return self._gemma4_original_get_image_features(
                    pixel_values,
                    image_position_ids,
                    **kwargs,
                )
            if (
                image_position_ids is not None
                and image_position_ids.shape[0] != pixel_values.shape[0]
            ):
                raise RuntimeError(
                    "Gemma 4 image pixels and position IDs must have the same image batch"
                )

            # The rollout contract is one image operator instance per request. Keep
            # exactly that arithmetic topology when several ragged Geo3K samples
            # share an FSDP microbatch, then restore Transformers' flattened image-
            # token output ABI in original image order.
            outputs = [
                self._gemma4_original_get_image_features(
                    pixel_values[index : index + 1],
                    (
                        None
                        if image_position_ids is None
                        else image_position_ids[index : index + 1]
                    ),
                    **kwargs,
                )
                for index in range(pixel_values.shape[0])
            ]
        if not all(
            isinstance(getattr(output, "last_hidden_state", None), torch.Tensor)
            and _is_valid_pooler_output(getattr(output, "pooler_output", None))
            for output in outputs
        ):
            raise RuntimeError(
                "Gemma 4 per-image invariant frontend requires last_hidden_state "
                "and pooler_output tensors"
            )
        combined = copy.copy(outputs[0])
        combined.last_hidden_state = torch.cat(
            [output.last_hidden_state for output in outputs], dim=0
        )
        combined.pooler_output = _combine_pooler_outputs(outputs)
        return combined


def _accepts_num_frames_per_video(fn: Any) -> bool:
    try:
        return "num_frames_per_video" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _slice_chunk_video_frames(
    video_frame_counts: Sequence[int],
    start: int,
    end: int,
) -> tuple[list[int], list[int]]:
    """Slice per-video frame counts overlapping ``[start, end)`` -> ``(chunk_counts, video_indices)``."""
    chunk_counts: list[int] = []
    video_indices: list[int] = []
    cursor = 0
    for vid_idx, count in enumerate(video_frame_counts):
        vid_start = cursor
        vid_end = cursor + int(count)
        cursor = vid_end
        ov_start = max(start, vid_start)
        ov_end = min(end, vid_end)
        if ov_end > ov_start:
            chunk_counts.append(ov_end - ov_start)
            video_indices.append(vid_idx)
    return chunk_counts, video_indices


def _scoped_get_video_features(
    self,
    pixel_values_videos,
    video_position_ids=None,
    num_frames_per_video=None,
    **kwargs,
):
    from invariant_kernel.integrations.transformers.gemma4.gemma4_vision import VISION_FRAME_CHUNK

    if (
        pixel_values_videos.ndim not in (3, 4)
        or video_position_ids is None
        or video_position_ids.ndim != pixel_values_videos.ndim
        or video_position_ids.shape[:-1] != pixel_values_videos.shape[:-1]
    ):
        raise ValueError('Gemma4 video pixels and positions require matching [videos,frames,patches] axes')
    if pixel_values_videos.ndim == 4:
        pixels = pixel_values_videos.flatten(0, 1)
        positions = video_position_ids.flatten(0, 1)
    else:
        pixels = pixel_values_videos
        positions = video_position_ids
    if not pixels.shape[0]:
        raise ValueError('Gemma4 video requires at least one frame')
    orig_fn = self._gemma4_original_get_video_features
    uses_flat_frames = _accepts_num_frames_per_video(orig_fn)
    video_frame_counts: list[int] | None = None
    if uses_flat_frames:
        if num_frames_per_video is not None:
            raw_counts = (
                num_frames_per_video.tolist()
                if isinstance(num_frames_per_video, torch.Tensor)
                else list(num_frames_per_video)
            )
            video_frame_counts = [int(c) for c in raw_counts]
            if (
                not video_frame_counts
                or any(c <= 0 for c in video_frame_counts)
                or sum(video_frame_counts) != int(pixels.shape[0])
            ):
                raise ValueError(
                    f"Gemma4 num_frames_per_video {video_frame_counts} must sum to "
                    f"total frame count {int(pixels.shape[0])}"
                )
        elif pixel_values_videos.ndim == 4:
            video_frame_counts = [int(pixel_values_videos.shape[1])] * int(
                pixel_values_videos.shape[0]
            )
        else:
            video_frame_counts = [int(pixels.shape[0])]
    with _scoped_vllm_vision_dispatch(), _one_vision_gather(self.vision_tower):
        with torch.autocast(
            device_type=pixel_values_videos.device.type,
            enabled=False,
        ):
            # The shared FA4 provider fixes the reduction while native pooling
            # and the invariant projector process complete frame batches.
            outputs = []
            chunk_video_indices: list[list[int]] = []
            for index in range(0, pixels.shape[0], VISION_FRAME_CHUNK):
                chunk_end = min(int(pixels.shape[0]), index + VISION_FRAME_CHUNK)
                chunk_pixels = pixels[index:chunk_end]
                chunk_positions = positions[index:chunk_end]
                if uses_flat_frames:
                    # transformers >= 5.19 flattened Gemma4Model.get_video_features to 3D
                    # [total_frames, patches, dim] with mandatory num_frames_per_video.
                    assert video_frame_counts is not None
                    chunk_counts, vid_ids = _slice_chunk_video_frames(
                        video_frame_counts, index, chunk_end
                    )
                    chunk_frames = torch.tensor(
                        chunk_counts,
                        dtype=torch.long,
                        device=chunk_pixels.device,
                    )
                    out = orig_fn(
                        chunk_pixels,
                        chunk_positions,
                        num_frames_per_video=chunk_frames,
                        **kwargs,
                    )
                    chunk_video_indices.append(vid_ids)
                else:
                    out = orig_fn(
                        chunk_pixels.unsqueeze(0),
                        chunk_positions.unsqueeze(0),
                        **kwargs,
                    )
                outputs.append(out)
    if not all(isinstance(getattr(out, 'last_hidden_state', None), torch.Tensor)
               and _is_valid_pooler_output(getattr(out, 'pooler_output', None)) for out in outputs):
        raise RuntimeError('Gemma4 batched video vision requires tensor model outputs')
    combined = copy.copy(outputs[0])
    combined.last_hidden_state = torch.cat([out.last_hidden_state for out in outputs], dim=0)
    if (
        uses_flat_frames
        and video_frame_counts is not None
        and all(
            isinstance(out.pooler_output, tuple) and len(out.pooler_output) == len(vid_ids)
            for out, vid_ids in zip(outputs, chunk_video_indices)
        )
    ):
        per_video: list[list[torch.Tensor]] = [[] for _ in range(len(video_frame_counts))]
        for out, vid_ids in zip(outputs, chunk_video_indices):
            for vid_idx, piece in zip(vid_ids, out.pooler_output):
                per_video[vid_idx].append(piece)
        combined.pooler_output = tuple(
            parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            for parts in per_video
        )
    else:
        combined.pooler_output = _combine_pooler_outputs(outputs)
    for name in ('hidden_states', 'attentions'):
        values = getattr(outputs[0], name, None)
        if values is not None:
            setattr(combined, name, tuple(torch.cat([getattr(out, name)[i] for out in outputs], dim=0)
                                         for i in range(len(values))))
    return combined


def _gemma4_core(model: torch.nn.Module) -> torch.nn.Module | None:
    candidate = getattr(model, "model", model)
    if hasattr(candidate, "vision_tower") and hasattr(candidate, "embed_vision"):
        return candidate
    return None


def install_gemma4_vllm_vision_frontend(
    model: torch.nn.Module,
    *,
    strict: bool = False,
) -> dict[str, int]:
    """Bind the target checkpoint's vLLM vision operators before FSDP."""
    core = _gemma4_core(model)
    if core is None:
        if strict:
            raise RuntimeError("Gemma 4 invariant vision route found no vision tower")
        return {
            "target_vision_linears": 0,
            "installed_vision_linears": 0,
            "target_vision_rms_norms": 0,
            "installed_vision_rms_norms": 0,
            "target_vision_rotaries": 0,
            "installed_vision_rotaries": 0,
            "scoped_feature_wrappers": 0,
            "vllm_provider_available": 0,
        }

    try:
        _load_vllm_vision_api()
    except ImportError as exc:
        if strict:
            raise RuntimeError(
                "Gemma 4 invariant vision requires the revision-pinned patched "
                "vLLM batch-invariant operator package"
            ) from exc
        return {
            "target_vision_linears": 0,
            "installed_vision_linears": 0,
            "target_vision_rms_norms": 0,
            "installed_vision_rms_norms": 0,
            "target_vision_rotaries": 0,
            "installed_vision_rotaries": 0,
            "scoped_feature_wrappers": 0,
            "vllm_provider_available": 0,
        }

    from invariant_kernel.integrations.transformers.gemma4.gemma4_vision import install_vision_attention

    installed_attention = install_vision_attention(core.vision_tower, strict=strict)
    roots = (core.vision_tower, core.embed_vision)
    linears = [
        module
        for root in roots
        for module in root.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    rms_norms = [
        module
        for root in roots
        for module in root.modules()
        if module.__class__.__name__ == "Gemma4RMSNorm"
    ]
    rotaries = [
        module
        for module in core.vision_tower.modules()
        if module.__class__.__name__ == "Gemma4VisionRotaryEmbedding"
    ]
    if strict and (
        len(linears) != GEMMA4_VISION_LINEAR_COUNT
        or len(rms_norms) != GEMMA4_VISION_RMS_NORM_COUNT
        or len(rotaries) != GEMMA4_VISION_ROTARY_COUNT
    ):
        raise RuntimeError(
            "Gemma 4 invariant vision graph mismatch for the qualified 26B-A4B "
            f"checkpoint: linears={len(linears)}, rms_norms={len(rms_norms)}, "
            f"rotaries={len(rotaries)}"
        )

    installed_linears = installed_norms = 0
    for module in linears:
        if getattr(module, "_gemma4_vllm_vision_linear_installed", False):
            continue
        module.forward = MethodType(_vllm_vision_linear_forward, module)
        module._gemma4_vllm_vision_linear_installed = True
        installed_linears += 1
    for module in rms_norms:
        if getattr(module, "_gemma4_vllm_vision_rms_norm_installed", False):
            continue
        if module in set(core.embed_vision.modules()) and not getattr(
            module,
            "with_scale",
            True,
        ):
            projection = getattr(core.embed_vision, "embedding_projection", None)
            width = getattr(projection, "in_features", None)
            if width is None:
                raise RuntimeError(
                    "Gemma 4 vision projector does not expose its RMSNorm width"
                )
            module.register_buffer(
                "_gemma4_vllm_identity_weight",
                torch.ones(
                    int(width),
                    dtype=getattr(projection.weight, "dtype", torch.bfloat16),
                    device=getattr(projection.weight, "device", None),
                ),
                persistent=False,
            )
        module.forward = MethodType(_vllm_vision_rms_norm_forward, module)
        module._gemma4_vllm_vision_rms_norm_installed = True
        installed_norms += 1

    installed_rotaries = 0
    for module in rotaries:
        if getattr(module, "_gemma4_vision_rotary_fp32_installed", False):
            continue
        module._gemma4_original_apply = module._apply
        module._apply = MethodType(_vision_rotary_fp32_apply, module)
        _restore_vision_rotary_fp32_buffers(module)
        module._gemma4_vision_rotary_fp32_installed = True
        installed_rotaries += 1

    wrappers = 0
    if not getattr(core, "_gemma4_vllm_image_features_installed", False):
        core._gemma4_original_get_image_features = core.get_image_features
        core.get_image_features = MethodType(_scoped_get_image_features, core)
        core._gemma4_vllm_image_features_installed = True
        wrappers += 1
    if hasattr(core, "get_video_features") and not getattr(
        core,
        "_gemma4_vllm_video_features_installed",
        False,
    ):
        core._gemma4_original_get_video_features = core.get_video_features
        core.get_video_features = MethodType(_scoped_get_video_features, core)
        core._gemma4_vllm_video_features_installed = True
        wrappers += 1

    stats = {
        "vision_fa4_attention_layers": installed_attention,
        "target_vision_linears": len(linears),
        "installed_vision_linears": installed_linears,
        "target_vision_rms_norms": len(rms_norms),
        "installed_vision_rms_norms": installed_norms,
        "target_vision_rotaries": len(rotaries),
        "installed_vision_rotaries": installed_rotaries,
        "scoped_feature_wrappers": wrappers,
        "vllm_provider_available": 1,
    }
    model._gemma4_invariant_vision_patch_stats = stats
    return stats


def require_frozen_gemma4_vision_tower(model: torch.nn.Module) -> int:
    core = _gemma4_core(model)
    if core is None:
        raise RuntimeError("Gemma 4 invariant vision route found no vision tower")
    trainable = [name for name, parameter in core.vision_tower.named_parameters() if parameter.requires_grad]
    if trainable:
        raise RuntimeError(
            "Gemma 4 vLLM vision operators are forward-only for the vision "
            f"tower; trainable parameters remain: {trainable[:8]}"
        )
    return sum(parameter.numel() for parameter in core.vision_tower.parameters())


__all__ = [
    "GEMMA4_VISION_LINEAR_COUNT",
    "GEMMA4_VISION_RMS_NORM_COUNT",
    "GEMMA4_VISION_ROTARY_COUNT",
    "install_gemma4_vllm_vision_frontend",
    "require_frozen_gemma4_vision_tower",
    "restore_gemma4_vision_rotary_fp32_buffers",
]
