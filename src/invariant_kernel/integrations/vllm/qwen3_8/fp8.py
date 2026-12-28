# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-copy SM100 FP8 W8A8 vLLM integration for Qwen3.8-Flash-Next.

Policy is controlled strictly via ``vllm_config.additional_config`` (no non-I/O
environment variables per Decision 0011):
- ``qwen38_fp8_w8a8`` (bool, default ``False``)
- ``qwen38_fp8_use_ue8m0`` (bool, default ``True``)
- ``qwen38_fp8_include_gdn`` (bool, default ``False``)

Routed MoE experts and eligible QSA (and optionally GDN) linear projections
store only single-copy fixed-address FP8 weights and DeepGEMM-layout scales,
streaming checkpoint and VeRL RL weight updates in-place (CUDA Graph safe) and
preserving sleep/wake CPU<->CUDA moves via ``Module._apply`` hooks.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from functools import wraps
import re
import threading
import types
from typing import Any

import torch
from torch import nn

from invariant_kernel.kernels.common.fp8.linear import (
    sm100_fp8_linear_eligible,
    sm100_fp8_linear_forward,
)
from invariant_kernel.kernels.common.fp8.quant import FP8_BLOCK_SIZE

from ..fp8_weights import (
    alloc_fp8_weight_buffers,
    copy_fp8_slice,
    init_dummy_fp8_buffers,
    quantize_for_fp8_dst,
    register_discardable_weight_attrs,
    wrap_fp8_module_apply,
)

_FP8_HOOK_MARKER = "_batch_invariant_qwen38_fp8_hook"
_MOE_CREATE_PATCHED = False
_MOE_POSTLOAD_PATCHED = False
_LINEAR_HOOKS_INSTALLED = False
_TLS = threading.local()

_PER_EXPERT_WEIGHT_RE = re.compile(
    r"^(?:experts\.)?(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3|w13)(?:\.weight)?$"
)
_QSA_SHARD_NAME_TO_ID = {"q": 0, "k": 1, "v": 2, "index_qk": 3}


def qwen38_fp8_policy(vllm_config: object) -> tuple[bool, bool, bool]:
    """Read typed FP8 W8A8 opt-in policy flags from ``vllm_config.additional_config``.

    Accepts both ``qwen38_fp8_*`` and ``qwen4_fp8_*`` keys so Qwen3.8 and
    Qwen4-35B-A3B share the exact same single-copy FP8 W8A8 vLLM pipeline.
    """
    cfg = getattr(vllm_config, "additional_config", None) or {}
    w8a8 = bool(cfg.get("qwen38_fp8_w8a8", False) or cfg.get("qwen4_fp8_w8a8", False))
    if "qwen4_fp8_use_ue8m0" in cfg:
        use_ue8m0 = bool(cfg["qwen4_fp8_use_ue8m0"])
    else:
        use_ue8m0 = bool(cfg.get("qwen38_fp8_use_ue8m0", True))
    include_gdn = bool(
        cfg.get("qwen38_fp8_include_gdn", False)
        or cfg.get("qwen4_fp8_include_gdn", False)
    )
    return (w8a8, use_ue8m0, include_gdn)


@torch.library.custom_op(
    "invariant_kernel::qwen38_rollout_fp8_moe", mutates_args=()
)
def qwen38_rollout_fp8_moe(
    x: torch.Tensor,
    router: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar: torch.Tensor,
    owner: int,
    max_tokens: int,
    use_ue8m0: bool,
    is_padding: torch.Tensor | None = None,
) -> torch.Tensor:
    """Opaque 0-ULP SM100 FP8 routed + BF16 shared MoE boundary for TorchDynamo/Inductor."""
    from invariant_kernel.kernels.qwen38.moe_fp8 import (
        qwen38_fp8_local_moe_forward,
    )
    from vllm import envs
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.utils.torch_utils import aux_stream

    if (
        is_padding is None
        and envs.VLLM_MOE_SKIP_PADDING
        and is_forward_context_available()
    ):
        mask = get_forward_context().is_padding
        if mask is not None:
            is_padding = mask[: x.shape[0]]

    stream = None
    if x.is_cuda and x.shape[0] and not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
        shared_stream = aux_stream()
        if x.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD:
            stream = shared_stream

    if x.is_cuda:
        from .moe_complete import _prepare_native_workspace

        _prepare_native_workspace(x.device)

    return qwen38_fp8_local_moe_forward(
        x,
        router,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        gate,
        up,
        down,
        scalar,
        owner=owner,
        max_tokens=max_tokens,
        shared_expert_stream=stream,
        is_padding=is_padding,
        use_ue8m0=bool(use_ue8m0),
    )[0]


def validate_rollout_fake_ep(
    router: torch.Tensor,
    w13: torch.Tensor,
    owner: int,
    label: str,
) -> None:
    """Validate Qwen4-family (256E/512E) rollout MoE EP sharding in fake custom-op kernels."""
    global_experts = int(router.shape[0])
    if global_experts not in (256, 512):
        raise ValueError(
            f"{label} requires global_experts in {{256, 512}}, got {global_experts}"
        )
    allowed_local = tuple(global_experts // ep for ep in (8, 4, 2, 1))
    local_experts = int(w13.shape[0])
    if local_experts not in allowed_local:
        raise ValueError(
            f"{label} requires local_experts in {set(allowed_local)} "
            f"for global_experts={global_experts}, got {local_experts}"
        )
    ep_size = global_experts // local_experts
    if owner not in range(ep_size):
        raise ValueError(f"{label} requires EP owner 0..{ep_size - 1}")


@qwen38_rollout_fp8_moe.register_fake
def _qwen38_rollout_fp8_moe_fake(
    x: torch.Tensor,
    router: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar: torch.Tensor,
    owner: int,
    max_tokens: int,
    use_ue8m0: bool,
    is_padding: torch.Tensor | None = None,
) -> torch.Tensor:
    del (
        w13_scale,
        w2_fp8,
        w2_scale,
        gate,
        up,
        down,
        scalar,
        max_tokens,
        use_ue8m0,
        is_padding,
    )
    validate_rollout_fake_ep(router, w13_fp8, owner, "Qwen4 FP8 rollout MoE")
    return torch.empty_like(x)


@torch.library.custom_op(
    "invariant_kernel::qwen38_sm100_fp8_linear", mutates_args=()
)
def qwen38_sm100_fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    """Opaque 0-ULP SM100 FP8 W8A8 DeepGEMM linear boundary for TorchDynamo/Inductor."""
    n, k = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    out = sm100_fp8_linear_forward(
        x_2d,
        w_fp8,
        w_scale,
        use_ue8m0=bool(use_ue8m0),
    )
    if x.ndim == 2:
        return out
    return out.view(*x.shape[:-1], n)


@qwen38_sm100_fp8_linear.register_fake
def _qwen38_sm100_fp8_linear_fake(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    del w_scale, use_ue8m0
    return x.new_empty((*x.shape[:-1], int(w_fp8.shape[0])), dtype=torch.bfloat16)


def _install_moe_create_weights_hook() -> bool:
    """Patch ``UnquantizedFusedMoEMethod.create_weights`` once to skip BF16 peaks when scoped."""
    global _MOE_CREATE_PATCHED
    if _MOE_CREATE_PATCHED:
        return True
    try:
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )
        from vllm.model_executor.utils import set_weight_attrs
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("vllm"):
            return False
        raise

    if not getattr(UnquantizedFusedMoEMethod.create_weights, _FP8_HOOK_MARKER, False):
        orig_create_weights = UnquantizedFusedMoEMethod.create_weights

        @wraps(orig_create_weights)
        def _fp8_aware_create_weights(
            self,
            layer: nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            if getattr(_TLS, "skip_bf16_moe_alloc_depth", 0) <= 0:
                return orig_create_weights(
                    self,
                    layer=layer,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size_per_partition=intermediate_size_per_partition,
                    params_dtype=params_dtype,
                    **extra_weight_attrs,
                )
            unpadded_intermediate = self.moe.intermediate_size_per_partition_unpadded
            unpadded_hidden = self.moe.hidden_dim_unpadded
            if self.moe.is_act_and_mul:
                w13_up_dim = 2 * intermediate_size_per_partition
                unpadded_up = (
                    2 * unpadded_intermediate
                    if unpadded_intermediate is not None
                    else w13_up_dim
                )
            else:
                w13_up_dim = intermediate_size_per_partition
                unpadded_up = (
                    unpadded_intermediate
                    if unpadded_intermediate is not None
                    else w13_up_dim
                )
            eff_hidden = unpadded_hidden if unpadded_hidden is not None else hidden_size
            eff_inter = (
                unpadded_intermediate
                if unpadded_intermediate is not None
                else intermediate_size_per_partition
            )
            layer._fp8_w13_shape = (int(num_experts), int(w13_up_dim), int(hidden_size))
            layer._fp8_w2_shape = (
                int(num_experts),
                int(hidden_size),
                int(intermediate_size_per_partition),
            )
            w13_placeholder = nn.Parameter(
                torch.empty(0, dtype=params_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight", w13_placeholder)
            set_weight_attrs(w13_placeholder, extra_weight_attrs)
            w13_placeholder.weight_loader_numel = (
                int(num_experts) * int(unpadded_up) * int(eff_hidden)
            )
            w2_placeholder = nn.Parameter(
                torch.empty(0, dtype=params_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight", w2_placeholder)
            set_weight_attrs(w2_placeholder, extra_weight_attrs)
            w2_placeholder.weight_loader_numel = (
                int(num_experts) * int(eff_hidden) * int(eff_inter)
            )
            return None

        setattr(_fp8_aware_create_weights, _FP8_HOOK_MARKER, True)
        UnquantizedFusedMoEMethod.create_weights = _fp8_aware_create_weights  # type: ignore[method-assign]

    _MOE_CREATE_PATCHED = True
    return True


def _install_moe_postload_hook() -> bool:
    """Patch ``UnquantizedFusedMoEMethod.process_weights_after_loading`` for FP8 experts."""
    global _MOE_POSTLOAD_PATCHED
    if _MOE_POSTLOAD_PATCHED:
        return True
    try:
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("vllm"):
            return False
        raise

    if not getattr(
        UnquantizedFusedMoEMethod.process_weights_after_loading,
        _FP8_HOOK_MARKER,
        False,
    ):
        orig_postload = UnquantizedFusedMoEMethod.process_weights_after_loading

        @wraps(orig_postload)
        def _fp8_aware_moe_postload(self, layer: nn.Module) -> None:
            if getattr(layer, "_qwen38_fp8_w8a8", False):
                layer.refresh_fp8_buffers()
                return
            return orig_postload(self, layer)

        setattr(_fp8_aware_moe_postload, _FP8_HOOK_MARKER, True)
        UnquantizedFusedMoEMethod.process_weights_after_loading = (  # type: ignore[method-assign]
            _fp8_aware_moe_postload
        )

    _MOE_POSTLOAD_PATCHED = True
    return True


@contextmanager
def fp8_routed_experts_creation_context():
    """Avoid transient BF16 routed-expert allocation while constructing an FP8 MoE block."""
    _install_moe_create_weights_hook()
    _install_moe_postload_hook()
    depth = getattr(_TLS, "skip_bf16_moe_alloc_depth", 0)
    _TLS.skip_bf16_moe_alloc_depth = depth + 1
    try:
        yield
    finally:
        _TLS.skip_bf16_moe_alloc_depth = depth


def _wrap_custom_quant_method_postload(layer: nn.Module) -> None:
    """Ensure non-standard or mock ``quant_method`` instances call ``refresh_fp8_buffers``."""
    qm = getattr(layer, "quant_method", None)
    if qm is None:
        return
    fn = getattr(qm, "process_weights_after_loading", None)
    if fn is None or getattr(fn, _FP8_HOOK_MARKER, False):
        return
    orig_fn = fn

    def _wrapped_postload(self_qm, target_layer: nn.Module) -> None:
        if getattr(target_layer, "_qwen38_fp8_w8a8", False):
            target_layer.refresh_fp8_buffers()
            return
        orig_fn(target_layer)

    setattr(_wrapped_postload, _FP8_HOOK_MARKER, True)
    qm.process_weights_after_loading = types.MethodType(_wrapped_postload, qm)


def _orient_3d_weight(routed_experts: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
    if getattr(routed_experts, "is_fused_checkpoint_transposed", False):
        orient = getattr(routed_experts, "_orient_fused_weight", None)
        if callable(orient):
            return orient(tensor, True)
        return tensor.transpose(-1, -2)
    return tensor


def slice_local_experts_3d(
    routed_experts: nn.Module,
    tensor: torch.Tensor,
    *,
    owner: int,
    local_experts: int,
    global_experts: int,
    expected_tail: tuple[int, int],
    name: str,
) -> torch.Tensor:
    """Validate and select local experts from a global ``[E_global, ...]`` or pre-filtered ``[E_local, ...]`` 3D tensor."""
    oriented = _orient_3d_weight(routed_experts, tensor)
    if oriented.ndim != 3 or tuple(oriented.shape[1:]) != expected_tail:
        raise ValueError(
            f"Unexpected 3D MoE tensor shape {tuple(oriented.shape)} for {name!r}, "
            f"expected trailing {expected_tail}"
        )
    num_e = int(oriented.shape[0])
    loc_e = int(local_experts)
    glob_e = int(global_experts)
    owner_i = int(owner)
    start = owner_i * loc_e
    stop = start + loc_e
    if loc_e <= 0 or glob_e <= 0 or owner_i < 0 or stop > glob_e:
        raise ValueError(
            f"EP owner {owner} out of range for local_experts={loc_e}, global_experts={glob_e}"
        )
    if num_e == glob_e:
        return oriented[start:stop]
    if num_e == loc_e:
        return oriented
    raise ValueError(
        f"Unexpected expert count {num_e} for {name!r} "
        f"(expected global {glob_e} or local {loc_e})"
    )


def _resolve_local_expert_id(
    routed_experts: nn.Module,
    expert_id: int,
    *,
    owner: int,
    local_experts: int,
) -> int:
    mapper = getattr(routed_experts, "_map_global_expert_id_to_local_expert_id", None)
    if callable(mapper):
        return int(mapper(int(expert_id)))
    start = owner * local_experts
    local_id = int(expert_id) - start
    if 0 <= local_id < local_experts:
        return local_id
    return -1


def convert_qwen38_routed_experts_to_fp8(
    routed_experts: nn.Module,
    *,
    owner: int,
    local_experts: int,
    use_ue8m0: bool = True,
    global_experts: int = 512,
    hidden_size: int = 2560,
    intermediate_size: int = 640,
    device: torch.device | None = None,
) -> nn.Module:
    """Convert a Qwen3.8 ``RoutedExperts`` module in-place to single-copy FP8 W8A8 storage.

    Drops permanent BF16 ``w13_weight`` / ``w2_weight`` storage (keeping tiny
    0-element parameter placeholders for vLLM's ``AutoWeightsLoader`` contract),
    allocates fixed-address ``_w13_fp8/_w13_scale`` and ``_w2_fp8/_w2_scale``,
    installs streaming per-expert and batched 3D fused weight loaders, wraps
    ``_apply`` for CPU<->CUDA sleep/wake moves, and hooks post-load readiness.
    """
    _install_moe_postload_hook()
    if getattr(routed_experts, "_qwen38_fp8_w8a8", False):
        if bool(getattr(routed_experts, "_fp8_use_ue8m0", True)) != bool(use_ue8m0):
            raise RuntimeError("Conflicting use_ue8m0 for already-converted FP8 RoutedExperts")
        return routed_experts

    w13_existing = getattr(routed_experts, "w13_weight", None)
    w2_existing = getattr(routed_experts, "w2_weight", None)
    if device is None:
        if isinstance(w13_existing, torch.Tensor):
            device = w13_existing.device
        elif isinstance(w2_existing, torch.Tensor):
            device = w2_existing.device
        else:
            device = torch.empty((), dtype=torch.bfloat16).device
    target_device = torch.device(device)

    w13_shape = tuple(
        getattr(
            routed_experts,
            "_fp8_w13_shape",
            (int(local_experts), int(2 * intermediate_size), int(hidden_size)),
        )
    )
    w2_shape = tuple(
        getattr(
            routed_experts,
            "_fp8_w2_shape",
            (int(local_experts), int(hidden_size), int(intermediate_size)),
        )
    )
    if len(w13_shape) != 3 or len(w2_shape) != 3:
        raise ValueError(f"Expected 3D MoE expert shapes, got w13={w13_shape}, w2={w2_shape}")
    if (
        w13_shape[1] % (2 * FP8_BLOCK_SIZE) != 0
        or w13_shape[2] % FP8_BLOCK_SIZE != 0
        or w2_shape[1] % FP8_BLOCK_SIZE != 0
        or w2_shape[2] % FP8_BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"Qwen3.8 FP8 MoE requires 128-aligned shapes, got w13={w13_shape}, w2={w2_shape}"
        )

    w13_fp8, w13_scale = alloc_fp8_weight_buffers(
        w13_shape, device=target_device, use_ue8m0=bool(use_ue8m0)
    )
    w2_fp8, w2_scale = alloc_fp8_weight_buffers(
        w2_shape, device=target_device, use_ue8m0=bool(use_ue8m0)
    )
    routed_experts._w13_fp8 = w13_fp8
    routed_experts._w13_scale = w13_scale
    routed_experts._w2_fp8 = w2_fp8
    routed_experts._w2_scale = w2_scale
    register_discardable_weight_attrs(
        routed_experts, ("_w13_fp8", "_w13_scale", "_w2_fp8", "_w2_scale")
    )
    routed_experts._qwen38_fp8_w8a8 = True
    routed_experts._fp8_use_ue8m0 = bool(use_ue8m0)
    routed_experts._fp8_owner = int(owner)
    routed_experts._fp8_local_experts = int(w13_shape[0])
    routed_experts._fp8_global_experts = int(global_experts)
    routed_experts._fp8_w13_shape = w13_shape
    routed_experts._fp8_w2_shape = w2_shape
    routed_experts._fp8_loaded = False
    routed_experts._fp8_ready = False

    w13_half = w13_shape[1] // 2
    orig_load_weights = getattr(routed_experts, "load_weights", None)

    @torch.no_grad()
    def _fp8_moe_weight_loader(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        del param
        local_id = _resolve_local_expert_id(
            routed_experts,
            expert_id,
            owner=routed_experts._fp8_owner,
            local_experts=routed_experts._fp8_local_experts,
        )
        if local_id < 0 or local_id >= routed_experts._fp8_local_experts:
            return False if return_success else None

        if shard_id in ("w1", "w3", "w13"):
            expected_n = w13_shape[1] if shard_id == "w13" else w13_half
            expected_shape = (expected_n, w13_shape[2])
            if tuple(loaded_weight.shape) != expected_shape:
                raise ValueError(
                    f"Unexpected shape {tuple(loaded_weight.shape)} for {weight_name!r} "
                    f"(shard_id={shard_id!r}, expected {expected_shape})"
                )
            row_start = w13_half if shard_id == "w3" else 0
            w_q, w_s = quantize_for_fp8_dst(
                loaded_weight,
                routed_experts._w13_fp8,
                use_ue8m0=routed_experts._fp8_use_ue8m0,
            )
            copy_fp8_slice(
                routed_experts._w13_fp8,
                routed_experts._w13_scale,
                w_q,
                w_s,
                expert_idx=local_id,
                row_start=row_start,
            )
        elif shard_id == "w2":
            expected_shape = (w2_shape[1], w2_shape[2])
            if tuple(loaded_weight.shape) != expected_shape:
                raise ValueError(
                    f"Unexpected shape {tuple(loaded_weight.shape)} for {weight_name!r} "
                    f"(shard_id='w2', expected {expected_shape})"
                )
            w_q, w_s = quantize_for_fp8_dst(
                loaded_weight,
                routed_experts._w2_fp8,
                use_ue8m0=routed_experts._fp8_use_ue8m0,
            )
            copy_fp8_slice(
                routed_experts._w2_fp8,
                routed_experts._w2_scale,
                w_q,
                w_s,
                expert_idx=local_id,
                row_start=0,
            )
        else:
            raise ValueError(
                f"Unsupported shard_id {shard_id!r} for Qwen3.8 FP8 RoutedExperts ({weight_name!r})"
            )

        routed_experts._fp8_loaded = True
        routed_experts._fp8_ready = False
        return True if return_success else None

    _fp8_moe_weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]

    def _slice_local_experts_3d(
        tensor: torch.Tensor, expected_tail: tuple[int, int], name: str
    ) -> torch.Tensor:
        return slice_local_experts_3d(
            routed_experts,
            tensor,
            owner=routed_experts._fp8_owner,
            local_experts=routed_experts._fp8_local_experts,
            global_experts=routed_experts._fp8_global_experts,
            expected_tail=expected_tail,
            name=name,
        )

    def _copy_3d_chunked(
        local_slice: torch.Tensor,
        dst_q: torch.Tensor,
        dst_s: torch.Tensor,
        *,
        use_ue8m0_flag: bool,
        chunk_experts: int = 64,
    ) -> None:
        total_e = int(local_slice.shape[0])
        for start in range(0, total_e, chunk_experts):
            stop = min(start + chunk_experts, total_e)
            chunk = local_slice[start:stop]
            w_q, w_s = quantize_for_fp8_dst(
                chunk,
                dst_q,
                use_ue8m0=use_ue8m0_flag,
            )
            copy_fp8_slice(dst_q[start:stop], dst_s[start:stop], w_q, w_s)

    @torch.no_grad()
    def _fp8_moe_load_weights(
        self_re: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        remaining: list[tuple[str, torch.Tensor]] = []
        for expert_name, loaded_weight in weights:
            clean = expert_name.removeprefix("experts.")
            if loaded_weight.ndim == 3 and clean in (
                "gate_up_proj",
                "gate_up_proj.weight",
                "w13_weight",
            ):
                local_slice = _slice_local_experts_3d(
                    loaded_weight, (w13_shape[1], w13_shape[2]), expert_name
                )
                _copy_3d_chunked(
                    local_slice,
                    self_re._w13_fp8,
                    self_re._w13_scale,
                    use_ue8m0_flag=self_re._fp8_use_ue8m0,
                )
                self_re._fp8_loaded = True
                self_re._fp8_ready = False
                yield "w13_weight"
                continue
            if loaded_weight.ndim == 3 and clean in (
                "down_proj",
                "down_proj.weight",
                "w2_weight",
            ):
                local_slice = _slice_local_experts_3d(
                    loaded_weight, (w2_shape[1], w2_shape[2]), expert_name
                )
                _copy_3d_chunked(
                    local_slice,
                    self_re._w2_fp8,
                    self_re._w2_scale,
                    use_ue8m0_flag=self_re._fp8_use_ue8m0,
                )
                self_re._fp8_loaded = True
                self_re._fp8_ready = False
                yield "w2_weight"
                continue

            match = _PER_EXPERT_WEIGHT_RE.match(expert_name)
            if match is not None and loaded_weight.ndim == 2:
                expert_id = int(match.group(1))
                proj = match.group(2)
                if proj in ("gate_proj", "w1"):
                    param_name, shard_id = "w13_weight", "w1"
                elif proj in ("up_proj", "w3"):
                    param_name, shard_id = "w13_weight", "w3"
                elif proj in ("gate_up_proj", "w13"):
                    param_name, shard_id = "w13_weight", "w13"
                else:
                    param_name, shard_id = "w2_weight", "w2"
                param = getattr(self_re, param_name)
                success = _fp8_moe_weight_loader(
                    param=param,
                    loaded_weight=loaded_weight,
                    weight_name=expert_name,
                    shard_id=shard_id,
                    expert_id=expert_id,
                    return_success=True,
                )
                if success:
                    yield param_name
                continue

            remaining.append((expert_name, loaded_weight))

        if remaining and callable(orig_load_weights):
            yield from orig_load_weights(remaining)
        elif remaining:
            keys = [k for k, _ in remaining]
            raise ValueError(
                f"Unhandled weight keys in Qwen3.8 FP8 RoutedExperts: {keys}"
            )

    @torch.no_grad()
    def _refresh_fp8_buffers(self_re: nn.Module) -> None:
        if not getattr(self_re, "_qwen38_fp8_w8a8", False):
            return
        for q_attr, s_attr in (
            ("_w13_fp8", "_w13_scale"),
            ("_w2_fp8", "_w2_scale"),
        ):
            q = getattr(self_re, q_attr, None)
            s = getattr(self_re, s_attr, None)
            if not isinstance(q, torch.Tensor) or not isinstance(s, torch.Tensor):
                raise RuntimeError(f"Qwen3.8 FP8 MoE storage {q_attr}/{s_attr} missing")
            if not self_re._fp8_loaded:
                init_dummy_fp8_buffers(q, s)
        self_re._fp8_ready = True

    def _mark_weights_updated(self_re: nn.Module) -> None:
        self_re._fp8_ready = False

    w13_placeholder = nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16, device=target_device),
        requires_grad=False,
    )
    w13_placeholder.weight_loader = _fp8_moe_weight_loader
    w13_placeholder.weight_loader_numel = int(w13_shape[0] * w13_shape[1] * w13_shape[2])
    routed_experts.register_parameter("w13_weight", w13_placeholder)

    w2_placeholder = nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16, device=target_device),
        requires_grad=False,
    )
    w2_placeholder.weight_loader = _fp8_moe_weight_loader
    w2_placeholder.weight_loader_numel = int(w2_shape[0] * w2_shape[1] * w2_shape[2])
    routed_experts.register_parameter("w2_weight", w2_placeholder)

    routed_experts.weight_loader = _fp8_moe_weight_loader  # type: ignore[method-assign]
    routed_experts.load_weights = types.MethodType(_fp8_moe_load_weights, routed_experts)  # type: ignore[method-assign]
    routed_experts._skip_layerwise_reload = True
    routed_experts.refresh_fp8_buffers = types.MethodType(
        _refresh_fp8_buffers, routed_experts
    )
    routed_experts.process_weights_after_loading = (  # type: ignore[method-assign]
        routed_experts.refresh_fp8_buffers
    )
    routed_experts.mark_weights_updated = types.MethodType(
        _mark_weights_updated, routed_experts
    )

    wrap_fp8_module_apply(
        routed_experts,
        lambda m: (
            (
                "_w13_fp8",
                "_w13_scale",
                tuple(m._w13_fp8.shape) if isinstance(m._w13_fp8, torch.Tensor) else w13_shape,
            ),
            (
                "_w2_fp8",
                "_w2_scale",
                tuple(m._w2_fp8.shape) if isinstance(m._w2_fp8, torch.Tensor) else w2_shape,
            ),
        ),
        use_ue8m0_fn=lambda m: bool(getattr(m, "_fp8_use_ue8m0", True)),
        loaded_fn=lambda m: bool(getattr(m, "_fp8_loaded", False)),
        enabled_fn=lambda m: bool(getattr(m, "_qwen38_fp8_w8a8", False)),
    )
    _wrap_custom_quant_method_postload(routed_experts)
    return routed_experts


def _detect_linear_kind(layer: nn.Module) -> str:
    if (
        hasattr(layer, "output_sizes")
        and hasattr(layer, "num_kv_head_replicas")
        and len(getattr(layer, "output_sizes")) == 4
    ):
        return "qsa_qkv_indexer"
    if hasattr(layer, "output_sizes") and not hasattr(layer, "num_kv_head_replicas"):
        return "merged_col"
    if hasattr(layer, "num_kv_head_replicas") and hasattr(layer, "total_num_heads"):
        return "qkv"
    if hasattr(layer, "input_size_per_partition") and hasattr(layer, "reduce_results"):
        return "row"
    if (
        hasattr(layer, "output_size_per_partition")
        and getattr(layer, "tp_size", 1) > 1
        and not hasattr(layer, "input_size_per_partition")
    ):
        return "col"
    return "replicated"


def convert_linear_to_fp8(
    layer: nn.Module,
    *,
    use_ue8m0: bool = True,
    device: torch.device | None = None,
) -> nn.Module:
    """Convert an eligible Qwen3.8 vLLM linear layer in-place to single-copy FP8 storage.

    Drops the permanent 2D BF16 ``weight`` Parameter (replacing it with a
    0-element 1D placeholder carrying a streaming FP8 ``weight_loader``),
    allocates fixed-address ``_fp8_weight`` and ``_fp8_scale`` buffers, wraps
    ``_apply`` for CPU<->CUDA sleep/wake moves, and hooks post-load readiness.
    """
    if getattr(layer, "_qwen38_fp8_w8a8", False):
        if bool(getattr(layer, "_fp8_use_ue8m0", True)) != bool(use_ue8m0):
            raise RuntimeError("Conflicting use_ue8m0 for already-converted FP8 linear")
        return layer

    if getattr(layer, "bias", None) is not None:
        raise ValueError(
            f"Qwen3.8 FP8 linear does not support bias on {getattr(layer, 'prefix', type(layer).__name__)}"
        )
    old_weight = getattr(layer, "weight", None)
    if not isinstance(old_weight, torch.Tensor) or old_weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor for FP8 linear conversion, got {type(old_weight)}"
        )
    n_local, k_local = int(old_weight.shape[0]), int(old_weight.shape[1])
    if not sm100_fp8_linear_eligible(k_local, n_local):
        raise ValueError(
            f"Linear shape {(n_local, k_local)} is ineligible for SM100 FP8 W8A8"
        )
    target_device = torch.device(device if device is not None else old_weight.device)
    kind = _detect_linear_kind(layer)
    was_sharded = bool(getattr(old_weight, "is_sharded_weight", False))

    w_fp8, w_scale = alloc_fp8_weight_buffers(
        (n_local, k_local), device=target_device, use_ue8m0=bool(use_ue8m0)
    )
    layer._fp8_weight = w_fp8
    layer._fp8_scale = w_scale
    register_discardable_weight_attrs(layer, ("_fp8_weight", "_fp8_scale"))
    layer._qwen38_fp8_w8a8 = True
    layer._fp8_use_ue8m0 = bool(use_ue8m0)
    layer._fp8_weight_shape = (n_local, k_local)
    layer._fp8_linear_kind = kind
    layer._fp8_loaded = False
    layer._fp8_ready = False

    def _quantize_and_copy(slice_tensor: torch.Tensor, row_start: int = 0) -> None:
        w_q, w_s = quantize_for_fp8_dst(
            slice_tensor,
            layer._fp8_weight,
            use_ue8m0=layer._fp8_use_ue8m0,
        )
        copy_fp8_slice(
            layer._fp8_weight,
            layer._fp8_scale,
            w_q,
            w_s,
            row_start=row_start,
        )
        layer._fp8_loaded = True
        layer._fp8_ready = False

    if kind == "qsa_qkv_indexer":
        output_sizes = [int(s) for s in layer.output_sizes]
        tp_size = int(getattr(layer, "tp_size", 1))
        num_kv_replicas = int(getattr(layer, "num_kv_head_replicas", 1))
        unsharded_sizes = (
            output_sizes[0],
            output_sizes[1] // num_kv_replicas,
            output_sizes[2] // num_kv_replicas,
            output_sizes[3] // tp_size,
        )
        for sid, size in enumerate(output_sizes):
            local_sz = size // tp_size
            if local_sz % FP8_BLOCK_SIZE != 0:
                raise ValueError(
                    f"QSA QKV+Indexer shard {sid} local size {local_sz} must be a multiple of {FP8_BLOCK_SIZE}"
                )

        @torch.no_grad()
        def _fp8_weight_loader(
            param: nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: int | str | tuple[int, ...] | None = None,
        ) -> None:
            if isinstance(loaded_shard_id, str):
                if loaded_shard_id not in _QSA_SHARD_NAME_TO_ID:
                    raise ValueError(f"Unknown QSA shard_id {loaded_shard_id!r}")
                loaded_shard_id = _QSA_SHARD_NAME_TO_ID[loaded_shard_id]

            if loaded_shard_id is None:
                if (
                    tuple(loaded_weight.shape) == (n_local, k_local)
                    and (
                        getattr(param, "is_sharded_weight", False)
                        or sum(unsharded_sizes) == n_local
                    )
                ):
                    _quantize_and_copy(loaded_weight, row_start=0)
                    return
                if loaded_weight.shape[0] != sum(unsharded_sizes):
                    raise ValueError(
                        f"Unexpected fused QSA weight shape {tuple(loaded_weight.shape)}, "
                        f"expected rows={sum(unsharded_sizes)} or local {n_local}"
                    )
                offset = 0
                for sid, full_sz in enumerate(unsharded_sizes):
                    _fp8_weight_loader(
                        param, loaded_weight.narrow(0, offset, full_sz), sid
                    )
                    offset += full_sz
                return

            if isinstance(loaded_shard_id, tuple):
                offset = 0
                for sid in loaded_shard_id:
                    full_sz = unsharded_sizes[int(sid)]
                    _fp8_weight_loader(
                        param, loaded_weight.narrow(0, offset, full_sz), int(sid)
                    )
                    offset += full_sz
                return

            sid = int(loaded_shard_id)
            if sid < 0 or sid >= len(output_sizes):
                raise ValueError(f"Invalid QSA shard_id {sid}")
            tp_rank = int(getattr(layer, "tp_rank", 0))
            shard_offset = sum(output_sizes[:sid]) // tp_size
            shard_size = output_sizes[sid] // tp_size
            if sid == 3:
                shard_rank = 0
            elif sid in (1, 2):
                shard_rank = tp_rank // num_kv_replicas
            else:
                shard_rank = tp_rank

            w_slice = loaded_weight
            if not getattr(param, "is_sharded_weight", False):
                w_slice = w_slice.narrow(0, shard_rank * shard_size, shard_size)
            if tuple(w_slice.shape) != (shard_size, k_local):
                raise ValueError(
                    f"QSA shard {sid} shape mismatch: got {tuple(w_slice.shape)}, "
                    f"expected {(shard_size, k_local)}"
                )
            _quantize_and_copy(w_slice, row_start=shard_offset)

    elif kind == "merged_col":
        output_sizes = [int(s) for s in layer.output_sizes]
        tp_size = int(getattr(layer, "tp_size", 1))
        for sid, size in enumerate(output_sizes):
            local_sz = size // tp_size
            if local_sz % FP8_BLOCK_SIZE != 0:
                raise ValueError(
                    f"MergedColumn shard {sid} local size {local_sz} must be a multiple of {FP8_BLOCK_SIZE}"
                )

        @torch.no_grad()
        def _fp8_weight_loader(
            param: nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: int | tuple[int, ...] | None = None,
        ) -> None:
            if loaded_shard_id is None:
                if (
                    tuple(loaded_weight.shape) == (n_local, k_local)
                    and (getattr(param, "is_sharded_weight", False) or tp_size == 1)
                ):
                    _quantize_and_copy(loaded_weight, row_start=0)
                    return
                if loaded_weight.shape[0] != sum(output_sizes):
                    raise ValueError(
                        f"Unexpected fused MergedColumn weight shape {tuple(loaded_weight.shape)}, "
                        f"expected rows={sum(output_sizes)}"
                    )
                offset = 0
                for sid, full_sz in enumerate(output_sizes):
                    _fp8_weight_loader(
                        param, loaded_weight.narrow(0, offset, full_sz), sid
                    )
                    offset += full_sz
                return

            if isinstance(loaded_shard_id, tuple):
                offset = 0
                for sid in loaded_shard_id:
                    full_sz = output_sizes[int(sid)]
                    _fp8_weight_loader(
                        param, loaded_weight.narrow(0, offset, full_sz), int(sid)
                    )
                    offset += full_sz
                return

            sid = int(loaded_shard_id)
            if sid < 0 or sid >= len(output_sizes):
                raise ValueError(f"Invalid MergedColumn shard_id {sid}")
            tp_rank = int(getattr(layer, "tp_rank", 0))
            shard_offset = sum(output_sizes[:sid]) // tp_size
            shard_size = output_sizes[sid] // tp_size
            w_slice = loaded_weight
            if not getattr(param, "is_sharded_weight", False):
                w_slice = w_slice.narrow(0, tp_rank * shard_size, shard_size)
            if tuple(w_slice.shape) != (shard_size, k_local):
                raise ValueError(
                    f"MergedColumn shard {sid} shape mismatch: got {tuple(w_slice.shape)}, "
                    f"expected {(shard_size, k_local)}"
                )
            _quantize_and_copy(w_slice, row_start=shard_offset)

    elif kind == "qkv":
        num_heads = int(layer.num_heads)
        num_kv_heads = int(layer.num_kv_heads)
        head_size = int(layer.head_size)
        v_head_size = int(getattr(layer, "v_head_size", head_size))
        total_num_heads = int(layer.total_num_heads)
        total_num_kv_heads = int(layer.total_num_kv_heads)
        num_kv_replicas = int(getattr(layer, "num_kv_head_replicas", 1))
        local_layout = {
            "q": (0, num_heads * head_size),
            "k": (num_heads * head_size, num_kv_heads * head_size),
            "v": ((num_heads + num_kv_heads) * head_size, num_kv_heads * v_head_size),
        }
        for key, (off, sz) in local_layout.items():
            if off % FP8_BLOCK_SIZE != 0 or sz % FP8_BLOCK_SIZE != 0:
                raise ValueError(
                    f"QKV shard {key!r} offset={off}/size={sz} must be multiples of {FP8_BLOCK_SIZE}"
                )

        @torch.no_grad()
        def _fp8_weight_loader(
            param: nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: str | None = None,
        ) -> None:
            if loaded_shard_id is None:
                full_q = total_num_heads * head_size
                full_k = total_num_kv_heads * head_size
                full_v = total_num_kv_heads * v_head_size
                if (
                    tuple(loaded_weight.shape) == (n_local, k_local)
                    and (
                        getattr(param, "is_sharded_weight", False)
                        or (full_q + full_k + full_v) == n_local
                    )
                ):
                    _quantize_and_copy(loaded_weight, row_start=0)
                    return
                _fp8_weight_loader(param, loaded_weight.narrow(0, 0, full_q), "q")
                _fp8_weight_loader(param, loaded_weight.narrow(0, full_q, full_k), "k")
                _fp8_weight_loader(
                    param, loaded_weight.narrow(0, full_q + full_k, full_v), "v"
                )
                return

            if loaded_shard_id not in local_layout:
                raise ValueError(f"Invalid QKV shard_id {loaded_shard_id!r}")
            tp_rank = int(getattr(layer, "tp_rank", 0))
            shard_offset, shard_size = local_layout[loaded_shard_id]
            shard_rank = (
                tp_rank if loaded_shard_id == "q" else tp_rank // num_kv_replicas
            )
            w_slice = loaded_weight
            if not getattr(param, "is_sharded_weight", False):
                w_slice = w_slice.narrow(0, shard_rank * shard_size, shard_size)
            if tuple(w_slice.shape) != (shard_size, k_local):
                raise ValueError(
                    f"QKV shard {loaded_shard_id!r} shape mismatch: got {tuple(w_slice.shape)}, "
                    f"expected {(shard_size, k_local)}"
                )
            _quantize_and_copy(w_slice, row_start=shard_offset)

    elif kind == "row":
        tp_size = int(getattr(layer, "tp_size", 1))

        @torch.no_grad()
        def _fp8_weight_loader(
            param: nn.Parameter, loaded_weight: torch.Tensor
        ) -> None:
            w_slice = loaded_weight
            if not getattr(param, "is_sharded_weight", False) and tp_size > 1:
                tp_rank = int(getattr(layer, "tp_rank", 0))
                w_slice = w_slice.narrow(1, tp_rank * k_local, k_local)
            if tuple(w_slice.shape) != (n_local, k_local):
                raise ValueError(
                    f"RowParallel FP8 weight shape mismatch: got {tuple(w_slice.shape)}, "
                    f"expected {(n_local, k_local)}"
                )
            _quantize_and_copy(w_slice, row_start=0)

    elif kind == "col":
        tp_size = int(getattr(layer, "tp_size", 1))

        @torch.no_grad()
        def _fp8_weight_loader(
            param: nn.Parameter, loaded_weight: torch.Tensor
        ) -> None:
            w_slice = loaded_weight
            if not getattr(param, "is_sharded_weight", False) and tp_size > 1:
                tp_rank = int(getattr(layer, "tp_rank", 0))
                w_slice = w_slice.narrow(0, tp_rank * n_local, n_local)
            if tuple(w_slice.shape) != (n_local, k_local):
                raise ValueError(
                    f"ColumnParallel FP8 weight shape mismatch: got {tuple(w_slice.shape)}, "
                    f"expected {(n_local, k_local)}"
                )
            _quantize_and_copy(w_slice, row_start=0)

    else:

        @torch.no_grad()
        def _fp8_weight_loader(
            param: nn.Parameter, loaded_weight: torch.Tensor
        ) -> None:
            del param
            if tuple(loaded_weight.shape) != (n_local, k_local):
                raise ValueError(
                    f"Replicated FP8 weight shape mismatch: got {tuple(loaded_weight.shape)}, "
                    f"expected {(n_local, k_local)}"
                )
            _quantize_and_copy(loaded_weight, row_start=0)

    @torch.no_grad()
    def _refresh_fp8_buffers(self_lin: nn.Module) -> None:
        if not getattr(self_lin, "_qwen38_fp8_w8a8", False):
            return
        if not isinstance(self_lin._fp8_weight, torch.Tensor) or not isinstance(
            self_lin._fp8_scale, torch.Tensor
        ):
            raise RuntimeError("Qwen3.8 FP8 linear storage missing")
        if not self_lin._fp8_loaded:
            init_dummy_fp8_buffers(self_lin._fp8_weight, self_lin._fp8_scale)
        self_lin._fp8_ready = True

    def _mark_weights_updated(self_lin: nn.Module) -> None:
        self_lin._fp8_ready = False

    placeholder = nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16, device=target_device),
        requires_grad=False,
    )
    placeholder.weight_loader = _fp8_weight_loader
    placeholder.weight_loader_numel = int(n_local * k_local)
    if was_sharded:
        placeholder.is_sharded_weight = True
    layer.register_parameter("weight", placeholder)
    layer.weight_loader = _fp8_weight_loader  # type: ignore[method-assign]
    layer.weight_loader_v2 = _fp8_weight_loader  # type: ignore[method-assign]
    layer._skip_layerwise_reload = True
    layer.refresh_fp8_buffers = types.MethodType(_refresh_fp8_buffers, layer)
    layer.process_weights_after_loading = layer.refresh_fp8_buffers  # type: ignore[method-assign]
    layer.mark_weights_updated = types.MethodType(_mark_weights_updated, layer)

    wrap_fp8_module_apply(
        layer,
        lambda m: (
            (
                "_fp8_weight",
                "_fp8_scale",
                tuple(m._fp8_weight.shape)
                if isinstance(m._fp8_weight, torch.Tensor)
                else (n_local, k_local),
            ),
        ),
        use_ue8m0_fn=lambda m: bool(getattr(m, "_fp8_use_ue8m0", True)),
        loaded_fn=lambda m: bool(getattr(m, "_fp8_loaded", False)),
        enabled_fn=lambda m: bool(getattr(m, "_qwen38_fp8_w8a8", False)),
    )
    _wrap_custom_quant_method_postload(layer)
    return layer


def maybe_run_qwen38_sm100_fp8_linear(
    layer: nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Dispatch single-copy FP8 Qwen3.8 vLLM linear layers through the opaque SM100 custom op."""
    if not getattr(layer, "_qwen38_fp8_w8a8", False):
        return None
    if bias is not None:
        raise RuntimeError("Qwen3.8 FP8 linear does not support bias")
    if not getattr(layer, "_fp8_ready", False):
        raise RuntimeError(
            "Qwen3.8 FP8 linear ran before post-load runtime preparation"
        )
    w_fp8 = getattr(layer, "_fp8_weight", None)
    w_scale = getattr(layer, "_fp8_scale", None)
    if not isinstance(w_fp8, torch.Tensor) or not isinstance(w_scale, torch.Tensor):
        raise RuntimeError("Qwen3.8 FP8 linear storage missing")
    return qwen38_sm100_fp8_linear(
        x,
        w_fp8,
        w_scale,
        bool(getattr(layer, "_fp8_use_ue8m0", True)),
    )


def _maybe_convert_projection(
    layer: nn.Module | None,
    name: str,
    *,
    use_ue8m0: bool,
    include_gdn: bool,
) -> bool:
    if layer is None or getattr(layer, "_qwen38_fp8_w8a8", False):
        return False
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return False
    from invariant_kernel.kernels.qwen38.linear_fp8 import (
        qwen38_is_fp8_linear_name,
    )

    if not qwen38_is_fp8_linear_name(
        name,
        (int(weight.shape[0]), int(weight.shape[1])),
        include_gdn=include_gdn,
        include_lm_head=False,
    ):
        return False
    convert_linear_to_fp8(layer, use_ue8m0=use_ue8m0)
    return True


def _extract_vllm_config(
    args: tuple[Any, ...], kwargs: dict[str, Any], pos_idx: int
) -> object | None:
    if "vllm_config" in kwargs and kwargs["vllm_config"] is not None:
        return kwargs["vllm_config"]
    if len(args) > pos_idx and args[pos_idx] is not None:
        return args[pos_idx]
    return None


def install_qwen38_fp8_linear_hooks() -> bool:
    """Install idempotent QSA/GDN FP8 conversion and post-load hooks into pinned vLLM."""
    global _LINEAR_HOOKS_INSTALLED
    if _LINEAR_HOOKS_INSTALLED:
        return True
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("vllm"):
            return False
        raise

    if not getattr(
        UnquantizedLinearMethod.process_weights_after_loading,
        _FP8_HOOK_MARKER,
        False,
    ):
        orig_lin_postload = UnquantizedLinearMethod.process_weights_after_loading

        @wraps(orig_lin_postload)
        def _fp8_aware_linear_postload(self, layer: nn.Module) -> None:
            if getattr(layer, "_qwen38_fp8_w8a8", False):
                layer.refresh_fp8_buffers()
                return
            return orig_lin_postload(self, layer)

        setattr(_fp8_aware_linear_postload, _FP8_HOOK_MARKER, True)
        UnquantizedLinearMethod.process_weights_after_loading = (  # type: ignore[method-assign]
            _fp8_aware_linear_postload
        )

    if not getattr(Qwen4ExpQSAAttention.__init__, _FP8_HOOK_MARKER, False):
        orig_qsa_init = Qwen4ExpQSAAttention.__init__

        @wraps(orig_qsa_init)
        def _fp8_qsa_init(self, *args, **kwargs) -> None:
            orig_qsa_init(self, *args, **kwargs)
            vllm_config = _extract_vllm_config(args, kwargs, 0)
            fp8_w8a8, use_ue8m0, include_gdn = qwen38_fp8_policy(vllm_config)
            if not fp8_w8a8:
                return
            base = (
                kwargs.get("prefix")
                or getattr(self, "layer_name", "")
                or "self_attn"
            )
            _maybe_convert_projection(
                getattr(self, "qkv_proj", None),
                f"{base}.qkv_proj",
                use_ue8m0=use_ue8m0,
                include_gdn=include_gdn,
            )
            _maybe_convert_projection(
                getattr(self, "o_proj", None),
                f"{base}.o_proj",
                use_ue8m0=use_ue8m0,
                include_gdn=include_gdn,
            )
            if not getattr(self, "fuse_indexer_projection", True):
                indexer = getattr(self, "indexer", None)
                if indexer is not None:
                    _maybe_convert_projection(
                        getattr(indexer, "index_qk_proj", None),
                        f"{base}.indexer.index_qk_proj",
                        use_ue8m0=use_ue8m0,
                        include_gdn=include_gdn,
                    )

        setattr(_fp8_qsa_init, _FP8_HOOK_MARKER, True)
        Qwen4ExpQSAAttention.__init__ = _fp8_qsa_init  # type: ignore[method-assign]

    if not getattr(QwenGatedDeltaNetAttention.__init__, _FP8_HOOK_MARKER, False):
        orig_gdn_init = QwenGatedDeltaNetAttention.__init__

        @wraps(orig_gdn_init)
        def _fp8_gdn_init(self, *args, **kwargs) -> None:
            orig_gdn_init(self, *args, **kwargs)
            vllm_config = _extract_vllm_config(args, kwargs, 1)
            fp8_w8a8, use_ue8m0, include_gdn = qwen38_fp8_policy(vllm_config)
            if not (fp8_w8a8 and include_gdn):
                return
            base = (
                kwargs.get("prefix")
                or getattr(self, "prefix", "")
                or "linear_attn"
            )
            _maybe_convert_projection(
                getattr(self, "in_proj_qkvz", None),
                f"{base}.in_proj_qkvz",
                use_ue8m0=use_ue8m0,
                include_gdn=include_gdn,
            )
            _maybe_convert_projection(
                getattr(self, "out_proj", None),
                f"{base}.out_proj",
                use_ue8m0=use_ue8m0,
                include_gdn=include_gdn,
            )

        setattr(_fp8_gdn_init, _FP8_HOOK_MARKER, True)
        QwenGatedDeltaNetAttention.__init__ = _fp8_gdn_init  # type: ignore[method-assign]

    _LINEAR_HOOKS_INSTALLED = True
    return True


__all__ = [
    "convert_linear_to_fp8",
    "convert_qwen38_routed_experts_to_fp8",
    "fp8_routed_experts_creation_context",
    "install_qwen38_fp8_linear_hooks",
    "maybe_run_qwen38_sm100_fp8_linear",
    "qwen38_fp8_policy",
    "qwen38_rollout_fp8_moe",
    "qwen38_sm100_fp8_linear",
    "slice_local_experts_3d",
]
