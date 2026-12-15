# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared VeRL / FSDP2 / vLLM compatibility helpers across model integrations."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import importlib
import inspect
import socket
from threading import RLock
from typing import Any

from invariant_kernel.kernels.qwen38.spec import (
    is_qwen38_flash_next_config,
    is_qwen4_35b_config,
    is_qwen4_family_config,
)

_construction_lock = RLock()


def is_qwen35_config(value: Any) -> bool:
    """Return True when ``value`` (or ``value.config``) is a Qwen3.5-MoE config."""
    config = getattr(value, "config", value)
    model_type = getattr(config, "model_type", None)
    if model_type in {"qwen3_5_moe", "qwen3_5_moe_text"}:
        return True
    text_config = getattr(config, "text_config", None)
    return getattr(text_config, "model_type", None) == "qwen3_5_moe_text"


def is_qwen38_config(value: Any) -> bool:
    """Return True when ``value`` (or ``value.config``) is a Qwen4-family (Qwen3.8/Qwen4-35B) config."""
    return is_qwen4_family_config(value)


def patch_verl_padding_without_flash_attn() -> None:
    """Keep VeRL's unpad/repad data transform independent of flash-attn."""
    from verl.utils import attention_utils

    current = attention_utils._get_attention_functions
    if (
        getattr(current, "_verl_torch_padding_fallback", False)
        or getattr(current, "_qwen35_torch_padding_fallback", False)
        or getattr(current, "_verl_flash_attn_padding_fallback", False)
    ):
        return

    try:
        from flash_attn.bert_padding import (  # type: ignore[import-not-found]
            index_first_axis,
            pad_input,
            rearrange,
            unpad_input,
        )
    except ModuleNotFoundError:
        import torch
        import torch.nn.functional as F
        from einops import rearrange

        def index_first_axis(input_tensor, indices):
            return torch.index_select(input_tensor, 0, indices)

        def unpad_input(hidden_states, attention_mask):
            batch_size, sequence_length = attention_mask.shape
            sequence_lengths = attention_mask.sum(dim=-1, dtype=torch.int32)
            indices = torch.nonzero(
                attention_mask.reshape(-1), as_tuple=False
            ).flatten()
            max_sequence_length = sequence_lengths.max().item()
            cumulative_lengths = F.pad(
                torch.cumsum(sequence_lengths, dim=0, dtype=torch.int32),
                (1, 0),
            )
            hidden_states = hidden_states.reshape(
                batch_size * sequence_length, *hidden_states.shape[2:]
            )
            return (
                index_first_axis(hidden_states, indices),
                indices,
                cumulative_lengths,
                max_sequence_length,
            )

        def pad_input(hidden_states, indices, batch_size, sequence_length):
            output = hidden_states.new_zeros(
                (batch_size * sequence_length, *hidden_states.shape[1:])
            )
            output.index_copy_(0, indices, hidden_states)
            return output.reshape(
                batch_size, sequence_length, *hidden_states.shape[1:]
            )

    def _get_attention_functions():
        return index_first_axis, pad_input, rearrange, unpad_input

    _get_attention_functions._verl_torch_padding_fallback = True
    attention_utils._get_attention_functions = _get_attention_functions


def patch_verl_vllm_reserved_ports() -> None:
    """Release VeRL's reserved vLLM ports before vLLM binds TCPStore sockets."""
    from verl.workers.rollout.vllm_rollout import vllm_async_server

    server_cls = vllm_async_server.vLLMHttpServer
    if getattr(server_cls.run_server, "_verl_reserved_port_release_patched", False):
        return

    original_run_server = server_cls.run_server

    async def _wrapped_run_server(self, *args, **kwargs):
        server_address = getattr(self, "_server_address", "")
        try:
            socket.inet_pton(socket.AF_INET6, server_address)
            ipv6_server = True
        except (OSError, TypeError):
            ipv6_server = False
        if ipv6_server:
            for port_attr, sock_attr in (
                ("_master_port", "_master_sock"),
                ("_dp_rpc_port", "_dp_rpc_sock"),
                ("_dp_master_port", "_dp_master_sock"),
            ):
                original = getattr(self, sock_attr, None)
                if original is None:
                    continue
                original.close()
                replacement = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                replacement.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                replacement.bind(("0.0.0.0", 0))
                setattr(self, port_attr, replacement.getsockname()[1])
                setattr(self, sock_attr, replacement)

        for attr in ("_master_sock", "_dp_rpc_sock", "_dp_master_sock"):
            sock = getattr(self, attr, None)
            if sock is None:
                continue
            sock.close()
            setattr(self, attr, None)
        return await original_run_server(self, *args, **kwargs)

    _wrapped_run_server._verl_reserved_port_release_patched = True
    _wrapped_run_server._original_run_server = original_run_server
    server_cls.run_server = _wrapped_run_server


@contextmanager
def native_fp32_param_groups(parameters):
    """Split selected FP32 Parameters into their own native FSDP2 param group."""
    import torch

    parameters = tuple(parameters)
    implementation = importlib.import_module("torch.distributed.fsdp._fully_shard._fully_shard")
    selected = {id(parameter) for parameter in parameters}
    if any(parameter.dtype is not torch.float32 for parameter in parameters):
        raise ValueError("native FP32 FSDP group requires unrounded FP32 Parameters")
    with _construction_lock:
        original = implementation._init_param_group
        expected = (
            "state",
            "params",
            "modules",
            "mesh_info",
            "post_forward_mesh_info",
            "device",
            "shard_placement_fn",
            "mp_policy",
            "offload_policy",
            "reshard_after_forward",
        )
        if tuple(inspect.signature(original).parameters) != expected:
            raise RuntimeError("unsupported Torch native FSDP2 parameter-group construction ABI")

        def initialize(
            state,
            params,
            modules,
            mesh_info,
            post_forward_mesh_info,
            device,
            shard_placement_fn,
            mp_policy,
            offload_policy,
            reshard_after_forward=True,
        ):
            fp32 = [p for p in params if id(p) in selected]
            ordinary = [p for p in params if id(p) not in selected]
            for group, policy in (
                (ordinary, mp_policy),
                (fp32, replace(mp_policy, param_dtype=None, reduce_dtype=torch.float32)),
            ):
                if group:
                    original(
                        state,
                        group,
                        modules,
                        mesh_info,
                        post_forward_mesh_info,
                        device,
                        shard_placement_fn,
                        policy,
                        offload_policy,
                        reshard_after_forward=reshard_after_forward,
                    )

        implementation._init_param_group = initialize
        try:
            yield
        finally:
            implementation._init_param_group = original


def unwrap_ray_actor_class(actor_class: Any, *, modified: bool = False) -> Any:
    """Unwrap a ``@ray.remote`` ActorClass to its underlying Python class.

    When ``modified=False`` (default), returns the original user-defined class
    (``__ray_actor_class__`` or ``__ray_metadata__.modified_class.__mro__[1]``),
    suitable for subclassing with ``@ray.remote`` or inspecting ``__mro__``.
    When ``modified=True``, returns Ray's live wrapper class
    (``__ray_metadata__.modified_class``) so method monkeypatches override
    Ray's generated method wrappers directly.
    """
    metadata = getattr(actor_class, "__ray_metadata__", None)
    modified_cls = getattr(metadata, "modified_class", None)
    if modified:
        if modified_cls is not None:
            return modified_cls
        return getattr(actor_class, "__ray_actor_class__", actor_class)
    raw = getattr(actor_class, "__ray_actor_class__", None)
    if raw is not None:
        return raw
    if modified_cls is not None and len(getattr(modified_cls, "__mro__", ())) > 1:
        return modified_cls.__mro__[1]
    return actor_class


__all__ = [
    "is_qwen35_config",
    "is_qwen38_config",
    "is_qwen38_flash_next_config",
    "is_qwen4_35b_config",
    "is_qwen4_family_config",
    "native_fp32_param_groups",
    "patch_verl_padding_without_flash_attn",
    "patch_verl_vllm_reserved_ports",
    "unwrap_ray_actor_class",
]
