# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Thin VeOmni adapter binding Qwen3.8-Flash-Next onto the shared invariant SM100 cores.

Allows the ``native_veomni`` and ``invariant_veomni`` arms of Qwen3.8-Flash-Next
RL to execute on the identical ``VeRL 0.9.1 + VeOmni 0.1.12 (FSDP2) + vLLM 0.32.0``
engine while switching only the device operators:

- **Native arm**: uses ``install_veomni_verl_compat()`` only, leaving VeOmni's
  native kernels and stock vLLM untouched.
- **Invariant arm**: calls ``apply_qwen38_veomni_verl_patches()`` (or standalone
  ``install_qwen38_veomni_forward(model)``), redirecting every Qwen3.8-Flash-Next
  operator (GDN + Conv1d + Gated Sigmoid RMSNorm + DeepGEMM/Four-Leaf O-Proj,
  QSA Indexer + Sparse Contiguous Attention, Gated Residual Grouped RMSNorm +
  SM100 Linear + Fused Glue, Complete SM100 CuTe MoE, PLE Grouped Norms + Value
  Linear + Segment-Reset ShortConv, Chunked Selected-Logprob LM-Head, and
  vLLM-matched Vision Tower) onto the existing
  ``invariant_kernel.integrations.transformers.qwen3_8`` and
  ``kernels/{common,gdn,qwen38}`` implementations with zero kernel duplication
  and zero ``nn.Parameter`` topology changes.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from functools import partial, wraps
import json
import math
import os
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F

from invariant_kernel.integrations.transformers._gradient_checkpointing import (
    call_with_gradient_checkpointing,
)
from invariant_kernel.integrations.transformers.qwen3_8.attention import (
    _gdn_attention_forward,
    _gdn_right_padded_lengths,
    _qsa_attention_forward,
    install_qwen38_attention_hf_forward,
)
from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
    install_chunked_output,
)
from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
    install_qwen38_gated_residual_hf_forward,
    qwen38_gr_inject_combine,
    qwen38_gr_inject_combine_and_block,
)
from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
    install_qwen38_moe_hf_forward,
    preserve_qwen38_fp32_state_across_module_to,
)
from invariant_kernel.integrations.transformers.qwen3_8.ple import (
    install_qwen38_ple_hf_forward,
)
from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
    enable_qsa_gradient_checkpointing,
)
from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import (
    _ACTIVE_ROWS,
    current_rows,
    prepare_rows,
)
from invariant_kernel.integrations.transformers.qwen3_8.vision import (
    install_qwen4_vision_hf_forward,
)
from invariant_kernel.integrations.verl._common import (
    is_qwen38_config,
    is_qwen4_35b_config,
    is_qwen4_family_config,
    patch_verl_padding_without_flash_attn,
    patch_verl_vllm_reserved_ports,
)
from invariant_kernel.kernels.qwen38.spec import (
    QWEN38_FLASH_NEXT_SPEC,
    QWEN4_35B_A3B_SPEC,
    Qwen4ModelSpec,
    resolve_qwen4_spec,
)

from ._common import (
    VeOmniModelSpec,
    align_text_rope_inv_freq_cpu_fp32,
    bind_veomni_rows_kwarg,
    build_veomni_eager_ops_config,
    install_qwen4_moe_veomni_verl_bridges,
    install_veomni_invariant_engine,
    install_veomni_multimodal_text_only_guard,
    install_veomni_row_metadata,
    layer_type as _layer_type,
    make_veomni_gdn_forward,
    refresh_veomni_vision_cache,
    resolve_veomni_ep_state as _qwen38_veomni_ep_state,
    text_model as _text_model,
    validate_veomni_engine_config,
    verify_veomni_ep_local_experts,
    visual_module as _visual_module,
)
from .compat import install_veomni_verl_compat

_FULL_ATTN_LAYER_TYPES = ("indexed_attention", "full_attention")
_ACTIVE_ROLLOUT_TP_SIZE: int | None = None


def _resolve_qwen4_rollout_tp_size(
    tp_size: int | None = None,
    *,
    spec: Qwen4ModelSpec = QWEN38_FLASH_NEXT_SPEC,
) -> int:
    if tp_size is not None:
        resolved = tp_size
    elif _ACTIVE_ROLLOUT_TP_SIZE is not None:
        resolved = _ACTIVE_ROLLOUT_TP_SIZE
    else:
        resolved = spec.default_rollout_tp
    if isinstance(resolved, bool) or int(resolved) not in (1, 2, 4, 8):
        raise ValueError(
            f"{spec.display_name} VeOmni requires rollout tp_size in (1, 2, 4, 8), got {resolved!r}"
        )
    return int(resolved)


def _resolve_qwen38_rollout_tp_size(tp_size: int | None = None) -> int:
    return _resolve_qwen4_rollout_tp_size(tp_size, spec=QWEN38_FLASH_NEXT_SPEC)


def _extract_rollout_tp_size(config: Any) -> int | None:
    rollout = (
        config.get("rollout")
        if isinstance(config, dict)
        else getattr(config, "rollout", None)
    )
    if rollout is None:
        return None
    raw_tp = (
        rollout.get("tensor_model_parallel_size")
        if isinstance(rollout, dict)
        else getattr(rollout, "tensor_model_parallel_size", None)
    )
    if raw_tp is None or isinstance(raw_tp, bool):
        return None
    tp_val = int(raw_tp)
    return tp_val if tp_val in (1, 2, 4, 8) else None


def _patch_verl_qwen38_rollout_tp_size() -> None:
    """Capture rollout ``tensor_model_parallel_size`` from VeRL worker config."""
    from verl.workers.engine_workers import ActorRolloutRefWorker

    current_init = ActorRolloutRefWorker.__init__
    if getattr(current_init, "_qwen38_rollout_tp_patched", False):
        return

    @wraps(current_init)
    def _wrapped_init(self, config, *args, **kwargs):
        global _ACTIVE_ROLLOUT_TP_SIZE
        tp_val = _extract_rollout_tp_size(config)
        if tp_val is not None:
            _ACTIVE_ROLLOUT_TP_SIZE = tp_val
        return current_init(self, config, *args, **kwargs)

    _wrapped_init._qwen38_rollout_tp_patched = True
    _wrapped_init._original_init = current_init
    ActorRolloutRefWorker.__init__ = _wrapped_init

build_qwen38_veomni_eager_ops_config = build_veomni_eager_ops_config


def _is_frozen_param_name(name: str) -> bool:
    return ".ple." in name or name.startswith("model.visual.") or name.startswith("visual.")


def is_ple_ngram_param_name(name: str) -> bool:
    """Return True iff ``name`` is a Qwen3.8 PLE ``ngram_embedding`` shard Parameter."""
    return ".ple_embedding.ngram_embedding." in name or name.startswith(
        "ple_embedding.ngram_embedding."
    )


def ple_ngram_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return all PLE ``ngram_embedding`` shard Parameters on ``model``."""
    return [
        param
        for name, param in model.named_parameters()
        if is_ple_ngram_param_name(name)
    ]


def _resolve_safetensors_weight_map(weights_path: str | Path | None) -> dict[str, Path]:
    """Map checkpoint parameter FQNs to local ``.safetensors`` file paths when available."""
    if not weights_path:
        return {}
    root = Path(weights_path)
    if not root.is_dir():
        return {}
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map") or {}
        return {str(k): root / str(v) for k, v in weight_map.items()}
    single_path = root / "model.safetensors"
    if single_path.is_file():
        from safetensors import safe_open

        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            return {str(k): single_path for k in handle.keys()}
    return {}


def _cpu_lookup_local_rows(
    self,
    shard_ids: torch.Tensor,
    row_ids: torch.Tensor,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """0-ULP bit-exact PLE n-gram lookup supporting CPU-resident BF16 shard tables.

    When ``ngram_embedding`` weights reside on CPU and ``shard_ids``/``row_ids``
    live on an accelerator, only the tiny index tensors are moved to CPU,
    ``F.embedding`` gathers exact BF16 rows on CPU into a pinned host staging
    buffer, and only the ``[N_rows, head_dim]`` result is copied back to the
    input device in ``output_dtype``.
    """
    first_embedding = self.ngram_embedding["shard_0"]
    first_weight = first_embedding.weight
    if hasattr(first_weight, "to_local"):
        first_weight = first_weight.to_local()

    target_device = row_ids.device
    out_dtype = output_dtype or first_weight.dtype
    if first_weight.device == target_device:
        orig_lookup = getattr(self, "_qwen38_orig_lookup_local_rows", None)
        if orig_lookup is not None:
            return orig_lookup(shard_ids, row_ids, output_dtype=output_dtype)

    n_rows = int(shard_ids.numel())
    head_dim = int(first_weight.shape[1])
    if n_rows == 0:
        return torch.empty((0, head_dim), dtype=out_dtype, device=target_device)

    weight_device = first_weight.device
    if weight_device.type != "cpu":
        raise RuntimeError(
            f"Qwen3.8 PLE lookup expects ngram_embedding on CPU or {target_device}, "
            f"got {weight_device}"
        )

    if target_device.type != "cpu":
        packed_cpu = torch.stack((shard_ids, row_ids), dim=0).to("cpu")
        shard_ids_cpu = packed_cpu[0]
        row_ids_cpu = packed_cpu[1]
    else:
        shard_ids_cpu = shard_ids
        row_ids_cpu = row_ids

    num_shards = len(self.ngram_embedding)
    order = torch.argsort(shard_ids_cpu, stable=True)
    shard_counts = torch.bincount(shard_ids_cpu, minlength=num_shards).tolist()
    if len(shard_counts) != num_shards or sum(shard_counts) != n_rows:
        raise RuntimeError(
            f"Qwen3.8 PLE lookup received out-of-range shard_ids for {num_shards} shards"
        )

    use_pinned = target_device.type == "cuda"
    if use_pinned:
        try:
            out_cpu = torch.empty(
                (n_rows, head_dim),
                dtype=out_dtype,
                device="cpu",
                pin_memory=True,
            )
        except RuntimeError:
            out_cpu = torch.empty((n_rows, head_dim), dtype=out_dtype, device="cpu")
    else:
        out_cpu = torch.empty((n_rows, head_dim), dtype=out_dtype, device="cpu")

    frozen_all = not any(emb.weight.requires_grad for emb in self.ngram_embedding.values())
    grad_ctx = torch.no_grad() if frozen_all else nullcontext()
    with grad_ctx:
        shard_start = 0
        for embedding, shard_count in zip(
            self.ngram_embedding.values(), shard_counts, strict=True
        ):
            shard_end = shard_start + shard_count
            if shard_end > shard_start:
                positions = order[shard_start:shard_end]
                weight = embedding.weight
                if hasattr(weight, "to_local"):
                    weight = weight.to_local()
                values = F.embedding(row_ids_cpu[positions], weight)
                if values.dtype is not out_dtype:
                    values = values.to(out_dtype)
                if frozen_all:
                    out_cpu.index_copy_(0, positions, values)
                else:
                    out_cpu = out_cpu.index_copy(0, positions, values)
            shard_start = shard_end

    if target_device.type == "cpu":
        return out_cpu
    return out_cpu.to(
        device=target_device,
        non_blocking=(target_device.type == "cuda" and out_cpu.is_pinned()),
    )


def _bind_ple_cpu_lookup(ple_emb: torch.nn.Module) -> None:
    if getattr(ple_emb, "_qwen38_cpu_lookup_bound", False):
        return
    if not hasattr(ple_emb, "_qwen38_orig_lookup_local_rows"):
        ple_emb._qwen38_orig_lookup_local_rows = ple_emb._lookup_local_rows
    ple_emb._lookup_local_rows = MethodType(_cpu_lookup_local_rows, ple_emb)
    ple_emb._qwen38_cpu_lookup_bound = True


def _replace_param_storage(
    param: torch.nn.Parameter,
    new_tensor: torch.Tensor,
) -> None:
    """Replace ``param`` storage in place while preserving Parameter identity across meta->cpu."""
    replacement = torch.nn.Parameter(new_tensor, requires_grad=False)
    torch.utils.swap_tensors(param, replacement)
    param.requires_grad_(False)
    param.grad = None


def _guard_ngram_embedding_cpu_bf16(ngram_module: torch.nn.ModuleDict) -> None:
    """Keep every ``ngram_embedding.shard_k.weight`` pinned to CPU BF16 across ``_apply``."""
    if getattr(ngram_module, "_qwen38_ple_cpu_apply_guarded", False):
        return

    def _guarded_apply(self_mod, fn, recurse=True):
        del recurse
        targets = (
            self_mod.values()
            if isinstance(self_mod, torch.nn.ModuleDict)
            else (self_mod,)
        )
        for emb in targets:
            weight = emb._parameters.get("weight")
            if weight is None:
                continue
            if weight.is_meta:
                probe = fn(torch.empty(0, dtype=torch.bfloat16, device="meta"))
                if not probe.is_meta:
                    _replace_param_storage(
                        weight,
                        torch.empty(weight.shape, dtype=torch.bfloat16, device="cpu"),
                    )
                    weight._qwen38_ple_cpu_offloaded = True
            else:
                if weight.device.type != "cpu" or weight.dtype is not torch.bfloat16:
                    raise RuntimeError(
                        "Qwen3.8 CPU-offloaded PLE ngram_embedding shard must remain on CPU "
                        f"in bfloat16, got device={weight.device} dtype={weight.dtype}"
                    )
        return self_mod

    ngram_module._apply = MethodType(_guarded_apply, ngram_module)
    ngram_module._qwen38_ple_cpu_apply_guarded = True
    for emb in ngram_module.values():
        if not getattr(emb, "_qwen38_ple_cpu_apply_guarded", False):
            emb._apply = MethodType(_guarded_apply, emb)
            emb._qwen38_ple_cpu_apply_guarded = True


def install_qwen38_ple_cpu_offload(
    model: torch.nn.Module,
    *,
    weights_path: str | Path | None = None,
) -> dict[str, Any]:
    """Keep Qwen3.8 PLE ``ngram_embedding`` shards frozen in CPU BF16 (0 GPU bytes).

    When ``weights_path`` points to a local safetensors checkpoint containing
    the ``ngram_embedding.shard_k.weight`` tensors, each shard is zero-copy
    ``mmap``-loaded in BF16 directly from disk so all local ranks share one
    read-only OS page-cache backing (~95.4 GiB total across all 8 ranks instead
    of 8 x 95.4 GiB private copies) and FSDP2 initialization skips broadcasting
    the 102.4 GB table over NCCL.
    """
    weight_map = _resolve_safetensors_weight_map(weights_path)
    ple_modules: list[tuple[str, torch.nn.Module]] = []
    for prefix, mod in model.named_modules():
        ngram = getattr(mod, "ngram_embedding", None)
        if isinstance(ngram, torch.nn.ModuleDict) and hasattr(mod, "_lookup_local_rows"):
            ple_modules.append((prefix, mod))

    all_params: list[torch.nn.Parameter] = []
    preloaded_names: set[str] = set()
    total_bytes = 0

    # Batch safetensors reads by shard file so each file is opened once.
    pending_mmap: dict[Path, list[tuple[str, torch.nn.Module, torch.nn.Embedding]]] = {}
    for prefix, ple_emb in ple_modules:
        for shard_name, emb in ple_emb.ngram_embedding.items():
            fqn = f"{prefix + '.' if prefix else ''}ngram_embedding.{shard_name}.weight"
            weight = emb.weight
            weight.requires_grad_(False)
            weight.grad = None
            if weight.is_meta and fqn in weight_map and weight_map[fqn].is_file():
                pending_mmap.setdefault(weight_map[fqn], []).append((fqn, ple_emb, emb))
            elif weight.is_meta:
                if weight.dtype is not torch.bfloat16:
                    _replace_param_storage(weight, weight.detach().to(dtype=torch.bfloat16))
            else:
                if weight.device.type != "cpu" or weight.dtype is not torch.bfloat16:
                    _replace_param_storage(
                        weight, weight.detach().to(device="cpu", dtype=torch.bfloat16)
                    )
            weight._qwen38_ple_cpu_offloaded = True
            all_params.append(weight)

    if pending_mmap:
        from safetensors import safe_open

        for shard_path, entries in pending_mmap.items():
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for fqn, ple_emb, emb in entries:
                    tensor = handle.get_tensor(fqn)
                    if tensor.dtype is not torch.bfloat16:
                        tensor = tensor.to(dtype=torch.bfloat16)
                    logical_rows = int(getattr(ple_emb, "rows_per_checkpoint_shard", tensor.shape[0]))
                    if tensor.ndim != 2 or tensor.shape[0] < logical_rows or tensor.shape[1] != emb.embedding_dim:
                        raise RuntimeError(
                            f"Qwen3.8 PLE checkpoint shard {fqn} has shape {tuple(tensor.shape)}, "
                            f"expected rows >= {logical_rows} and dim == {emb.embedding_dim}"
                        )
                    _replace_param_storage(emb.weight, tensor)
                    emb.weight._qwen38_ple_cpu_offloaded = True
                    emb.weight._qwen38_ple_cpu_mmap_loaded = True
                    preloaded_names.add(fqn)

    for _prefix, ple_emb in ple_modules:
        _guard_ngram_embedding_cpu_bf16(ple_emb.ngram_embedding)
        _bind_ple_cpu_lookup(ple_emb)
        for emb in ple_emb.ngram_embedding.values():
            total_bytes += emb.weight.numel() * 2  # BF16 storage bytes

    return {
        "ple_ngram_shards": len(all_params),
        "ple_ngram_cpu_bf16_bytes": total_bytes,
        "ple_ngram_mmap_preloaded": len(preloaded_names),
        "ple_ngram_preloaded_names": preloaded_names,
        "ple_ngram_params": all_params,
    }


def _prepare_qwen38_ple_cpu_offload(
    module: torch.nn.Module,
    weights_path: str | None,
) -> tuple[list[torch.nn.Parameter], set[str], dict[str, Any]]:
    info = install_qwen38_ple_cpu_offload(module, weights_path=weights_path)
    audit = {
        "ple_ngram_cpu_offload": bool(info["ple_ngram_shards"] > 0),
        "ple_ngram_shards": int(info["ple_ngram_shards"]),
        "ple_ngram_cpu_bf16_bytes": int(info["ple_ngram_cpu_bf16_bytes"]),
        "ple_ngram_mmap_preloaded": int(info["ple_ngram_mmap_preloaded"]),
    }
    return info["ple_ngram_params"], info["ple_ngram_preloaded_names"], audit


def _wrap_qwen38_text_only_output(inner_self: Any, outputs: Any) -> Any:
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpModelOutputWithPast,
    )

    return Qwen4ExpModelOutputWithPast(**dict(outputs), rope_deltas=inner_self.rope_deltas)


def _freeze_qwen38_before_forward(module: torch.nn.Module, is_ref: bool) -> dict[str, int]:
    # Freeze frozen PLE n-gram shards and vision tower before FSDP2 wraps
    # the module and before _build_optimizer collects trainable params.
    frozen_ple_params = 0
    frozen_visual_params = 0
    for name, param in module.named_parameters():
        if is_ref or _is_frozen_param_name(name):
            param.requires_grad_(False)
            if ".ple." in name:
                frozen_ple_params += param.numel()
            elif name.startswith(("model.visual.", "visual.")):
                frozen_visual_params += param.numel()
    return {
        "frozen_ple_parameters": frozen_ple_params,
        "frozen_visual_parameters": frozen_visual_params,
    }


def _post_parallelize_qwen38(module: torch.nn.Module, engine: Any) -> None:
    from torch.distributed.tensor import DTensor

    is_ref = bool(engine.engine_config.forward_only)
    for name, param in module.named_parameters():
        if is_ref or _is_frozen_param_name(name):
            param.requires_grad_(False)
        if is_ple_ngram_param_name(name):
            if (
                isinstance(param, DTensor)
                or param.device.type != "cpu"
                or param.dtype is not torch.bfloat16
                or param.requires_grad
            ):
                raise RuntimeError(
                    f"Qwen3.8 PLE ngram shard {name} must stay an unsharded frozen CPU BF16 "
                    f"Parameter after FSDP2 parallelization (got type={type(param).__name__}, "
                    f"device={param.device}, dtype={param.dtype}, requires_grad={param.requires_grad})"
                )
    resolved_spec = getattr(module, "_qwen4_resolved_spec", QWEN38_FLASH_NEXT_SPEC)
    resolved_tp_size = getattr(
        module, "_qwen4_resolved_tp_size", resolved_spec.default_rollout_tp
    )
    ep_size, _, _ = _qwen38_veomni_ep_state()
    verify_veomni_ep_local_experts(
        module,
        ep_size=ep_size,
        num_experts=resolved_spec.moe.num_experts,
        expert_class_name="Qwen4ExpTextExperts",
        model_label=resolved_spec.display_name,
    )
    if getattr(module, "_qwen38_veomni_defer_vision_install", False):
        vision_census = install_qwen4_vision_hf_forward(
            module,
            spec=resolved_spec,
            tp_size=resolved_tp_size,
        )
        refresh_veomni_vision_cache(module)
        census = getattr(module, "_qwen38_veomni_operator_census", None)
        if isinstance(census, dict):
            census["vision"] = vision_census
        module._qwen38_veomni_defer_vision_install = False
    if not is_ref and engine.model_config.enable_gradient_checkpointing:
        enable_qsa_gradient_checkpointing(module)


_veomni_gdn_forward = make_veomni_gdn_forward(
    lambda *a, **kw: _gdn_attention_forward(*a, **kw),
    rows_kwarg="_qwen38_rows",
    current_rows_fn=current_rows,
    model_label="Qwen3.8",
    pop_varlen=True,
    validate_only_if_packed=True,
)


def _veomni_qsa_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Adapt VeOmni ``Qwen4ExpTextDecoderLayer`` varlen kwargs onto Q38 HF QSA."""
    rows = bind_veomni_rows_kwarg(
        kwargs,
        rows_kwarg="_qwen38_rows",
        current_rows_fn=current_rows,
        model_label="Qwen3.8",
        pop_varlen=True,
        validate_only_if_packed=True,
    )
    # VeOmni's Qwen4ExpTextModel passes attention_mask=None to decoder_layer;
    # recover the original [B, S] mask stored on dense RowMetadata.
    if (
        attention_mask is None
        and rows is not None
        and not rows.packed
        and rows.masks
    ):
        attention_mask = rows.masks[0][0]
    return _qsa_attention_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=past_key_values,
        **kwargs,
    )


def _veomni_ple_forward(
    self,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    past_key_values: Any | None,
    conv_mask: torch.Tensor | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,
    packed_seq_lens: list[int] | tuple[int, ...] | None = None,
    packed_positions: torch.Tensor | None = None,
    packed_boundary_indices: torch.Tensor | None = None,
    **_kwargs: Any,
) -> torch.Tensor:
    """Adapt VeOmni's sharded FP32 PLE + packed kwargs onto Q38 invariant PLE."""
    del cu_seq_lens_q, packed_seq_lens, packed_boundary_indices
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_mask_to_padding_states
    from invariant_kernel.kernels.common.reductions import sum_last_dim

    rows = current_rows()
    if rows is not None and rows.packed:
        if past_key_values is not None:
            raise RuntimeError("Qwen3.8 VeOmni packed PLE forward is stateless")
        valid_tokens = rows.valid_tokens
        if valid_tokens <= 0:
            raise RuntimeError("Qwen3.8 VeOmni packed PLE forward requires positive valid tokens")
        valid_hidden = hidden_states[:, :valid_tokens]
        valid_input_ids = input_ids[:, :valid_tokens]
        if (
            packed_positions is not None
            and tuple(packed_positions.shape) == (1, input_ids.shape[1])
            and valid_tokens == input_ids.shape[1]
        ):
            local_positions = packed_positions
        else:
            local_positions = torch.cat(
                [
                    torch.arange(length, device=valid_input_ids.device, dtype=torch.long)
                    for length in rows.lengths
                ]
            ).unsqueeze(0)
        # VeOmni stores ngram_embedding shards in FP32 and accepts output_dtype
        # so sparse lookups return hidden_states.dtype without casting the full table.
        embeddings = self.ple_embedding(
            valid_input_ids,
            None,
            output_dtype=valid_hidden.dtype,
            packed_positions=local_positions,
        )
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query = self.norm_query(valid_hidden).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = sum_last_dim(key * query) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        normalized = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        conv_parts = []
        cursor = 0
        for length in rows.lengths:
            conv_parts.append(self._short_conv(normalized[:, cursor : cursor + length], None))
            cursor += length
        conv_out = torch.cat(conv_parts, dim=1) if len(conv_parts) > 1 else conv_parts[0]
        valid_out = gated_value + conv_out
        return rows.scatter(valid_out.squeeze(0))

    embeddings = self.ple_embedding(
        input_ids,
        past_key_values,
        output_dtype=hidden_states.dtype,
    )
    key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
    value = self.value_proj(embeddings)
    query = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
    gate = sum_last_dim(key * query) / math.sqrt(self.hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    normalized = self.norm_conv(gated_value.flatten(-2))
    gated_value = gated_value.flatten(-2)
    if conv_mask is not None:
        gated_value = apply_mask_to_padding_states(gated_value, conv_mask)
        normalized = apply_mask_to_padding_states(normalized, conv_mask)
    return gated_value + self._short_conv(normalized, past_key_values)


def _veomni_qwen38_decoder_layer_body(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    past_key_values: Any | None = None,
    ple_input_ids: torch.Tensor | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,
    packed_seq_lens: list[int] | tuple[int, ...] | None = None,
    ple_packed_positions: torch.Tensor | None = None,
    ple_packed_boundary_indices: torch.Tensor | None = None,
    qsa_metadata: Any | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """VeOmni Qwen4Exp decoder layer with 0-ULP fused SM100 GR inject-combine."""
    if self.ple is not None:
        cached_single_segment = (
            past_key_values is not None
            and packed_seq_lens is not None
            and len(packed_seq_lens) == 1
        )
        hidden_states = hidden_states + self.ple(
            hidden_states,
            ple_input_ids,
            past_key_values,
            conv_mask=conv_mask,
            cu_seq_lens_q=None if cached_single_segment else cu_seq_lens_q,
            packed_seq_lens=packed_seq_lens,
            packed_positions=ple_packed_positions,
            packed_boundary_indices=ple_packed_boundary_indices,
        )

    hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
    if self.layer_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states,
            cache_params=past_key_values,
            attention_mask=conv_mask,
            cu_seq_lens_q=cu_seq_lens_q,
            packed_seq_lens=packed_seq_lens,
            **kwargs,
        )
    else:
        hidden_states, _ = self.self_attn(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cu_seq_lens_q=cu_seq_lens_q,
            packed_seq_lens=packed_seq_lens,
            qsa_metadata=qsa_metadata,
            **kwargs,
        )

    hidden_states, hyper_input, injection_weights = qwen38_gr_inject_combine_and_block(
        hyper_input, hidden_states, injection_weights, self.mlp_hyper_connection
    )
    hidden_states = self.mlp(hidden_states)

    hidden_states = qwen38_gr_inject_combine(hyper_input, hidden_states, injection_weights)
    return hidden_states


@wraps(_veomni_qwen38_decoder_layer_body)
def _veomni_qwen38_decoder_layer_forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
    return call_with_gradient_checkpointing(
        self, _veomni_qwen38_decoder_layer_body, *args, **kwargs
    )


def _preserve_qwen38_a_log_across_module_to(model: torch.nn.Module) -> None:
    """Keep GDN ``A_log`` Parameters and RoPE ``inv_freq`` buffers in FP32 across ``model.to``."""
    preserve_qwen38_fp32_state_across_module_to(model)


def _resolve_model_qwen4_spec(
    model: torch.nn.Module,
    spec: Qwen4ModelSpec | None = None,
) -> Qwen4ModelSpec:
    if spec is not None:
        return spec
    cfg = getattr(model, "config", None)
    if cfg is not None and is_qwen4_family_config(cfg):
        try:
            return resolve_qwen4_spec(cfg)
        except ValueError:
            pass
    return QWEN38_FLASH_NEXT_SPEC


def install_qwen4_veomni_forward(
    model: torch.nn.Module,
    *,
    spec: Qwen4ModelSpec | None = None,
    strict: bool = True,
    install_vision: bool = True,
    max_tokens: int | None = None,
    ep_tree_leaves: int | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    tp_size: int | None = None,
) -> dict[str, Any]:
    """Bind all Qwen4-family (Qwen3.8 / Qwen4-35B) invariant SM100 operators onto VeOmni.

    Reuses the existing ``integrations.transformers.qwen3_8`` HF installers
    without duplicating kernel or autograd logic, adapting VeOmni's packed
    ``cu_seqlens`` / ``packed_seq_lens`` / sharded FP32 PLE contracts cleanly.
    """
    resolved_spec = _resolve_model_qwen4_spec(model, spec)
    if getattr(model, "mtp", None) is not None:
        raise RuntimeError(
            f"{resolved_spec.display_name} VeOmni invariant forward does not admit MTP heads"
        )

    resolved_tp_size = _resolve_qwen4_rollout_tp_size(tp_size, spec=resolved_spec)
    if ep_tree_leaves is None:
        if resolved_spec.slug == "qwen38":
            if resolved_tp_size == 8:
                resolved_ep_tree_leaves = 8
            elif resolved_tp_size == 4:
                resolved_ep_tree_leaves = 4
            elif not strict and resolved_tp_size == 1:
                resolved_ep_tree_leaves = 0
            else:
                raise RuntimeError(
                    "Qwen3.8 VeOmni invariant forward requires rollout tp_size in (4, 8) "
                    f"when ep_tree_leaves is auto-derived; got tp_size={resolved_tp_size}"
                )
        else:
            if resolved_tp_size == 1:
                resolved_ep_tree_leaves = 0
            elif resolved_tp_size in (4, 8):
                resolved_ep_tree_leaves = resolved_tp_size
            else:
                raise RuntimeError(
                    f"{resolved_spec.display_name} VeOmni invariant forward requires rollout "
                    f"tp_size in (1, 4, 8) when ep_tree_leaves is auto-derived; "
                    f"got tp_size={resolved_tp_size}"
                )
    else:
        resolved_ep_tree_leaves = int(ep_tree_leaves)

    text = _text_model(model)
    layers = list(getattr(text, "layers", ()))
    linear_layers = [layer for layer in layers if _layer_type(layer) == "linear_attention"]
    full_layers = [layer for layer in layers if _layer_type(layer) in _FULL_ATTN_LAYER_TYPES]
    bad_a_log = [
        index
        for index, layer in enumerate(linear_layers)
        if layer.linear_attn.A_log.dtype is not torch.float32
    ]
    if bad_a_log:
        raise RuntimeError(
            f"{resolved_spec.display_name} invariant VeOmni forward requires checkpoint-exact FP32 A_log; "
            f"layers {bad_a_log[:8]} have non-FP32 dtype. Keep A_log in FP32 before "
            "weight loading rather than upcasting an already-rounded BF16 Parameter."
        )

    before_params = tuple((name, id(param)) for name, param in model.named_parameters())

    attn_census = install_qwen38_attention_hf_forward(
        model,
        strict=strict,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
        fp8_include_gdn=fp8_include_gdn,
        tp_size=resolved_tp_size,
    )
    gr_census = install_qwen38_gated_residual_hf_forward(model, strict=strict)
    moe_census = install_qwen38_moe_hf_forward(
        model,
        max_tokens=max_tokens,
        strict=strict,
        ep_state_fn=_qwen38_veomni_ep_state,
        ep_tree_leaves=resolved_ep_tree_leaves,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
    )
    ple_census = install_qwen38_ple_hf_forward(model, strict=strict)

    # Rebind GDN, QSA, and PLE module forwards onto the VeOmni-kwarg shims while
    # keeping all child projections, grouped norms, and SM100 kernels untouched.
    for layer in linear_layers:
        layer.linear_attn.forward = MethodType(_veomni_gdn_forward, layer.linear_attn)
        layer.linear_attn._qwen38_veomni_gdn = True
    for layer in full_layers:
        layer.self_attn.forward = MethodType(_veomni_qsa_attention_forward, layer.self_attn)
        layer.self_attn._qwen38_veomni_qsa = True
    for module in text.modules():
        if module.__class__.__name__ == "Qwen4ExpTextPLELayer":
            module.forward = MethodType(_veomni_ple_forward, module)
            module._qwen38_veomni_ple = True
            ple_emb = getattr(module, "ple_embedding", None)
            if ple_emb is not None and hasattr(ple_emb, "_lookup_local_rows"):
                _bind_ple_cpu_lookup(ple_emb)

    for layer in layers:
        if not hasattr(layer, "_qwen38_original_decoder_forward"):
            layer._qwen38_original_decoder_forward = layer.forward
            layer.forward = MethodType(_veomni_qwen38_decoder_layer_forward, layer)
            layer._qwen38_fused_gr_inject_combine = True

    veomni_spec = _QWEN4_35B_SPEC if resolved_spec.slug == "qwen4_35b" else _QWEN38_SPEC
    install_veomni_row_metadata(text, veomni_spec)
    install_veomni_multimodal_text_only_guard(model, veomni_spec)
    align_text_rope_inv_freq_cpu_fp32(model, veomni_spec)
    install_chunked_output(model)
    _preserve_qwen38_a_log_across_module_to(model)

    vision_census: dict[str, Any] | None = None
    defer_vision_install = False
    if install_vision:
        visual = _visual_module(model)
        if visual is not None:
            num_blocks = len(getattr(visual, "blocks", ()))
            if strict or num_blocks > 0:
                if visual.pos_embed.weight.is_meta:
                    defer_vision_install = True
                else:
                    vision_census = install_qwen4_vision_hf_forward(
                        model,
                        spec=resolved_spec,
                        tp_size=resolved_tp_size,
                        strict=strict,
                    )
                    refresh_veomni_vision_cache(model)

    if tuple((name, id(param)) for name, param in model.named_parameters()) != before_params:
        raise RuntimeError(
            f"{resolved_spec.display_name} VeOmni invariant binding changed Parameter topology"
        )

    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False

    census: dict[str, Any] = {
        "model_slug": resolved_spec.slug,
        "layers": len(layers),
        "gdn_layers": len(linear_layers),
        "full_attention_layers": len(full_layers),
        "fp32_A_log": len(linear_layers),
        "ep_tree_leaves": resolved_ep_tree_leaves,
        "attention": attn_census,
        "gated_residual": gr_census,
        "moe": moe_census,
        "ple": ple_census,
        "vision": vision_census,
    }
    if fp8_w8a8:
        census["fp8_w8a8"] = True
        census["fp8_use_ue8m0"] = bool(fp8_use_ue8m0)
        census["fp8_include_gdn"] = bool(fp8_include_gdn)
        census["tp_size"] = resolved_tp_size
    model._qwen4_resolved_spec = resolved_spec
    model._qwen4_resolved_tp_size = resolved_tp_size
    model._qwen38_veomni_invariant_installed = True
    model._qwen38_veomni_defer_vision_install = defer_vision_install
    model._qwen38_veomni_operator_census = census
    return census


install_qwen38_veomni_forward = install_qwen4_veomni_forward


_QWEN38_SPEC = VeOmniModelSpec(
    model_label="Qwen3.8",
    attr_prefix="_qwen38",
    candidate_name="qwen3.8-flash-next-veomni-invariant",
    log_prefix="QWEN38_VEOMNI_INVARIANT_TRAINING_ROUTE",
    selected_logprob_provider="qwen38_vllm_dag_selected_logprobs",
    is_target_config=is_qwen38_config,
    text_model_fn=_text_model,
    active_rows_var=_ACTIVE_ROWS,
    prepare_rows_fn=prepare_rows,
    row_validator=_gdn_right_padded_lengths,
    install_forward_fn=install_qwen38_veomni_forward,
    wrap_text_only_output_fn=_wrap_qwen38_text_only_output,
    num_experts=QWEN38_FLASH_NEXT_SPEC.moe.num_experts,
    expected_a_log_count=QWEN38_FLASH_NEXT_SPEC.expected_a_log_count,
    expected_a_log_scalars=QWEN38_FLASH_NEXT_SPEC.expected_a_log_scalars,
    rows_kwarg="_qwen38_rows",
    publication_patch_attr="_qwen38_veomni_publication_patched",
    pop_rows_in_decoder=True,
    reject_shared_prefix_plan=False,
    strip_text_kwargs=("images_seqlens", "qwen4_exp_position_ids_layout"),
    set_packed_seq_lens=True,
    mask_mapping_keys=("full_attention", "indexed_attention", "linear_attention"),
    pop_mm_keys=(
        "image_mask",
        "video_mask",
        "multimodal_metadata",
        "qwen4_exp_position_ids_layout",
        "images_seqlens",
        "tail_padding_length",
    ),
    pass_ple_input_ids=True,
    export_trainable_only=True,
    supports_expert_parallel=True,
    is_frozen_param_name=_is_frozen_param_name,
    freeze_before_forward_fn=_freeze_qwen38_before_forward,
    prepare_cpu_offloaded_params_fn=_prepare_qwen38_ple_cpu_offload,
    post_parallelize_fn=_post_parallelize_qwen38,
)


_QWEN38_FP8_SPEC = replace(
    _QWEN38_SPEC,
    candidate_name="qwen3.8-flash-next-veomni-invariant-fp8",
    log_prefix="QWEN38_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE",
    install_forward_fn=partial(
        install_qwen4_veomni_forward,
        spec=QWEN38_FLASH_NEXT_SPEC,
        fp8_w8a8=True,
    ),
)

_QWEN4_35B_SPEC = replace(
    _QWEN38_SPEC,
    model_label="Qwen4-35B-A3B",
    candidate_name="qwen4-35b-a3b-veomni-invariant",
    log_prefix="QWEN4_35B_VEOMNI_INVARIANT_TRAINING_ROUTE",
    is_target_config=is_qwen4_35b_config,
    install_forward_fn=partial(
        install_qwen4_veomni_forward,
        spec=QWEN4_35B_A3B_SPEC,
    ),
    num_experts=QWEN4_35B_A3B_SPEC.moe.num_experts,
    expected_a_log_count=QWEN4_35B_A3B_SPEC.expected_a_log_count,
    expected_a_log_scalars=QWEN4_35B_A3B_SPEC.expected_a_log_scalars,
)

_QWEN4_35B_FP8_SPEC = replace(
    _QWEN4_35B_SPEC,
    candidate_name="qwen4-35b-a3b-veomni-invariant-fp8",
    log_prefix="QWEN4_35B_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE",
    install_forward_fn=partial(
        install_qwen4_veomni_forward,
        spec=QWEN4_35B_A3B_SPEC,
        fp8_w8a8=True,
    ),
)


def _spec_for_mode(
    *,
    spec: Qwen4ModelSpec = QWEN38_FLASH_NEXT_SPEC,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    tp_size: int | None = None,
) -> VeOmniModelSpec:
    base_spec = _QWEN4_35B_SPEC if spec.slug == "qwen4_35b" else _QWEN38_SPEC
    fp8_spec = _QWEN4_35B_FP8_SPEC if spec.slug == "qwen4_35b" else _QWEN38_FP8_SPEC
    if not fp8_w8a8:
        if tp_size is None:
            return base_spec
        return replace(
            base_spec,
            install_forward_fn=partial(
                install_qwen4_veomni_forward,
                spec=spec,
                tp_size=tp_size,
            ),
        )
    if fp8_use_ue8m0 and not fp8_include_gdn and tp_size is None:
        return fp8_spec
    return replace(
        fp8_spec,
        install_forward_fn=partial(
            install_qwen4_veomni_forward,
            spec=spec,
            fp8_w8a8=True,
            fp8_use_ue8m0=fp8_use_ue8m0,
            fp8_include_gdn=fp8_include_gdn,
            tp_size=tp_size,
        ),
    )


def _validate_veomni_engine_config(
    engine: Any,
    *,
    spec: Qwen4ModelSpec = QWEN38_FLASH_NEXT_SPEC,
) -> None:
    target = _QWEN4_35B_SPEC if spec.slug == "qwen4_35b" else _QWEN38_SPEC
    validate_veomni_engine_config(engine, target)


def _patch_verl_qwen38_veomni_engine(
    *,
    spec: Qwen4ModelSpec = QWEN38_FLASH_NEXT_SPEC,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    tp_size: int | None = None,
) -> None:
    """Install Qwen4-family build, freeze, FSDP2 mixed-precision, and export hooks."""
    from verl.workers.engine.veomni import transformer_impl as veomni_ti

    target_spec = _spec_for_mode(
        spec=spec,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
        fp8_include_gdn=fp8_include_gdn,
        tp_size=tp_size,
    )
    mode_key = (
        spec.slug,
        bool(fp8_w8a8),
        bool(fp8_use_ue8m0),
        bool(fp8_include_gdn),
        None if tp_size is None else int(tp_size),
    )
    engine_cls = veomni_ti.VeOmniEngine
    current_build = engine_cls._build_model_optimizer
    if getattr(current_build, "_qwen38_veomni_invariant_patched", False):
        if getattr(current_build, "_qwen38_veomni_mode_key", None) == mode_key:
            return
        orig = getattr(current_build, "_original_build_model_optimizer", None)
        if orig is not None:
            engine_cls._build_model_optimizer = orig
    install_veomni_invariant_engine(target_spec)
    if getattr(engine_cls._build_model_optimizer, "_qwen38_veomni_invariant_patched", False):
        engine_cls._build_model_optimizer._qwen38_veomni_mode_key = mode_key
        engine_cls._build_model_optimizer._qwen38_veomni_spec = target_spec


def apply_qwen4_veomni_verl_patches(
    *,
    spec: Qwen4ModelSpec = QWEN38_FLASH_NEXT_SPEC,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    tp_size: int | None = None,
) -> None:
    """Apply the complete Qwen4-family invariant contract on VeRL's ``model_engine: veomni``."""
    from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import (
        install_qwen38_invariant_logprobs,
    )
    from invariant_kernel.integrations.verl.qwen3_8.lifecycle import (
        install_qwen38_publication_lifecycle,
    )
    from invariant_kernel.integrations.verl.qwen3_8.output_policy import (
        install_qwen38_output_policy,
    )
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker
    from invariant_kernel.integrations.verl.vllm_compat import (
        install_verl_vllm_fused_moe_compatibility,
    )

    setup_worker()
    install_veomni_verl_compat()
    install_qwen4_moe_veomni_verl_bridges()
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ.setdefault(
        "VLLM_PLUGINS",
        "invariant_kernel_qwen38,invariant_kernel_qwen38_gdn,"
        "invariant_kernel_qwen38_qsa,invariant_kernel_qwen38_moe",
    )
    install_verl_vllm_fused_moe_compatibility()
    patch_verl_padding_without_flash_attn()
    install_qwen38_invariant_logprobs(strict=True)
    install_qwen38_output_policy()
    install_qwen38_publication_lifecycle()
    _patch_verl_qwen38_rollout_tp_size()
    _patch_verl_qwen38_veomni_engine(
        spec=spec,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
        fp8_include_gdn=fp8_include_gdn,
        tp_size=tp_size,
    )
    patch_verl_vllm_reserved_ports()


def apply_qwen38_veomni_verl_patches(
    *,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    fp8_include_gdn: bool = False,
    tp_size: int | None = None,
) -> None:
    """Apply the complete Qwen3.8 invariant contract on VeRL's ``model_engine: veomni``."""
    apply_qwen4_veomni_verl_patches(
        spec=QWEN38_FLASH_NEXT_SPEC,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
        fp8_include_gdn=fp8_include_gdn,
        tp_size=tp_size,
    )


def get_qwen38_veomni_task_runner() -> Any:
    """Return the Ray ``TaskRunnerV1`` actor class for Qwen3.8 invariant VeOmni RL."""
    from invariant_kernel.integrations.veomni.main_ppo import Qwen38VeOmniInvariantTaskRunner

    return Qwen38VeOmniInvariantTaskRunner


def get_qwen4_35b_veomni_task_runner() -> Any:
    """Return the Ray ``TaskRunnerV1`` actor class for Qwen4-35B-A3B invariant VeOmni RL."""
    from invariant_kernel.integrations.veomni.main_ppo import Qwen4_35BVeOmniInvariantTaskRunner

    return Qwen4_35BVeOmniInvariantTaskRunner


__all__ = [
    "apply_qwen38_veomni_verl_patches",
    "apply_qwen4_veomni_verl_patches",
    "build_qwen38_veomni_eager_ops_config",
    "get_qwen38_veomni_task_runner",
    "get_qwen4_35b_veomni_task_runner",
    "install_qwen38_ple_cpu_offload",
    "install_qwen38_veomni_forward",
    "install_qwen4_moe_veomni_verl_bridges",
    "install_qwen4_veomni_forward",
    "is_ple_ngram_param_name",
    "ple_ngram_parameters",
]
