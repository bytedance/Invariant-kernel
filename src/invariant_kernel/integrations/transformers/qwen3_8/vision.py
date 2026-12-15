# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Q38 HF vision binding to the shared Qwen3-VL rollout operator graph.

Reuse the Q35 frontend for the checkpoint-identical 27-block vision geometry.
Linear calls consume the selected vLLM runtime's invariant provider directly;
Parameters and the ordinary Linear backward remain owned by Hugging Face.
"""
from __future__ import annotations

from types import MethodType

import torch

from invariant_kernel.kernels.qwen38.spec import (
    QWEN38_FLASH_NEXT_SPEC,
    QWEN4_35B_A3B_SPEC,
    QWEN4_FAMILY_VISION_MODEL_TYPES,
    Qwen4ModelSpec,
)

from ..qwen3_5.invariant_vision import (
    VllmVisionLinear,
    install_qwen35_vllm_vision_frontend,
)


def _patch_embed_forward(self, hidden_states):
    """Preserve the rollout patch projection's single BF16 rounding.

    The native Conv3d linear path adds bias to the FP32 accumulator before
    casting its output. The ordinary invariant Linear helper instead rounds
    the GEMM to BF16 before adding bias; that changes image embeddings.
    Use the existing fused-bias provider for this frozen projection only.
    """
    from invariant_kernel.kernels.common.training_vision import matmul_persistent

    hidden_states = hidden_states.to(dtype=self.proj.weight.dtype)
    weight = self.proj.weight.view(self.embed_dim, -1)
    return matmul_persistent(hidden_states, weight.t(), bias=self.proj.bias)


def _reduce_vision_leaves_bf16(leaves: list[torch.Tensor]) -> torch.Tensor:
    n = len(leaves)
    if n == 2:
        return leaves[0] + leaves[1]
    if n == 4:
        return (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
    if n == 8:
        return (
            ((leaves[0] + leaves[1]) + (leaves[2] + leaves[3]))
            + ((leaves[4] + leaves[5]) + (leaves[6] + leaves[7]))
        )
    raise RuntimeError(f"Qwen4 vision RowParallelLinear requires tp_size in (2, 4, 8), got {n}")


class _Qwen4VisionRowLinear(VllmVisionLinear):
    @staticmethod
    def forward(ctx, hidden_states, weight, bias, tp_size: int = 4):
        from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1]).contiguous()
        w = weight.to(device=x.device, dtype=x.dtype).contiguous()
        b = (
            None
            if bias is None
            else bias.to(device=x.device, dtype=x.dtype).contiguous()
        )
        ctx.save_for_backward(
            x, weight, bias if bias is not None else weight.new_empty(0)
        )
        ctx.input_shape = shape
        ctx.has_bias = bias is not None
        if tp_size not in (2, 4, 8) or x.shape[-1] % tp_size:
            raise RuntimeError(
                f"Qwen4 vision RowParallelLinear requires {tp_size} equal K shards, "
                f"got K={x.shape[-1]}"
            )
        width = x.shape[-1] // tp_size
        leaves = [
            linear_batch_invariant(
                x[:, rank * width : (rank + 1) * width].contiguous(),
                w[:, rank * width : (rank + 1) * width].contiguous(),
                b if rank == 0 else None,
            )
            for rank in range(tp_size)
        ]
        # Native RowParallelLinear adds bias only on TP rank 0, before P2P tree reduction.
        output = _reduce_vision_leaves_bf16(leaves)
        return output.view(*shape[:-1], output.shape[-1])

    @staticmethod
    def backward(ctx, grad_output):
        dx, dw, db = VllmVisionLinear.backward(ctx, grad_output)
        return dx, dw, db, None


def _make_row_linear(tp_size: int):
    def _row_linear(self, hidden_states):
        return _Qwen4VisionRowLinear.apply(hidden_states, self.weight, self.bias, tp_size)

    return _row_linear


def install_qwen4_vision_hf_forward(
    model,
    *,
    spec: Qwen4ModelSpec | None = None,
    tp_size: int | None = None,
    strict: bool = True,
):
    """Bind a materialized Qwen4-family (Qwen3.8 / Qwen4-35B) vision tower without replacing Parameters."""
    visual = model.model.visual
    config = visual.config
    out_hidden_size = int(getattr(config, "out_hidden_size", -1))
    if (
        getattr(config, "model_type", None) not in QWEN4_FAMILY_VISION_MODEL_TYPES
        or (
            int(getattr(config, "hidden_size", -1)),
            int(getattr(config, "patch_size", -1)),
            int(getattr(config, "temporal_patch_size", -1)),
        )
        != (1152, 16, 2)
        or out_hidden_size not in (2048, 2560)
    ):
        raise RuntimeError("unsupported Qwen4 vision checkpoint geometry")
    resolved_spec = (
        spec
        if spec is not None
        else (QWEN4_35B_A3B_SPEC if out_hidden_size == 2048 else QWEN38_FLASH_NEXT_SPEC)
    )
    if resolved_spec.vision.out_hidden_size != out_hidden_size:
        raise RuntimeError(
            f"Qwen4 vision out_hidden_size={out_hidden_size} disagrees with "
            f"{resolved_spec.display_name} ({resolved_spec.vision.out_hidden_size})"
        )
    resolved_tp = (
        resolved_spec.default_rollout_tp if tp_size is None else int(tp_size)
    )
    if resolved_tp not in (1, 2, 4, 8):
        raise ValueError(
            f"Qwen4 vision requires tp_size in (1, 2, 4, 8), got {resolved_tp!r}"
        )
    if visual.pos_embed.weight.is_meta:
        raise RuntimeError("Qwen4 vision binding requires materialized position buffers")
    before = tuple((name, id(p)) for name, p in visual.named_parameters())
    census = install_qwen35_vllm_vision_frontend(model, strict=strict)
    rows = [visual.merger.linear_fc2]
    for block in visual.blocks:
        rows.extend((block.attn.proj, block.mlp.linear_fc2))
    expected_rows = 55 if strict else 1 + 2 * len(visual.blocks)
    if len(rows) != expected_rows or not visual.blocks:
        raise RuntimeError(f"Qwen4 vision requires {expected_rows} output projections")
    if resolved_tp > 1:
        row_fn = _make_row_linear(resolved_tp)
        for module in rows:
            module.forward = MethodType(row_fn, module)
        row_parallel_count = len(rows)
        row_parallel_tree = f"BF16 pairwise TP{resolved_tp} with rank-0 local bias"
    else:
        # TP=1 keeps VllmVisionLinear directly (zero split overhead, exact 0-ULP match).
        row_parallel_count = 0
        row_parallel_tree = "direct TP1 VllmVisionLinear (no split)"
    visual.patch_embed.forward = MethodType(_patch_embed_forward, visual.patch_embed)
    if before != tuple((name, id(p)) for name, p in visual.named_parameters()):
        raise RuntimeError("Qwen4 vision binding changed Parameter identity")
    visual._rot_pos_ids_cache = {}
    visual._vision_model_label = (
        "Qwen3.8" if resolved_spec.slug == "qwen38" else resolved_spec.display_name
    )
    visual._qwen38_invariant_vision_frontend = True
    visual._qwen4_vision_tp_size = resolved_tp
    return {
        **census,
        "linear_provider": "vllm_pinned_batch_invariant",
        "row_parallel_projections": row_parallel_count,
        "row_parallel_tree": row_parallel_tree,
        "vision_tp_size": resolved_tp,
        "frontend_parent": "qwen35_vllm_vision_frontend",
    }


def install_qwen38_vision_hf_forward(model, *, tp_size: int = 4, strict: bool = True):
    """Backward-compatible Qwen3.8 wrapper around ``install_qwen4_vision_hf_forward``."""
    return install_qwen4_vision_hf_forward(
        model, spec=QWEN38_FLASH_NEXT_SPEC, tp_size=tp_size, strict=strict
    )


__all__ = [
    "_patch_embed_forward",
    "install_qwen38_vision_hf_forward",
    "install_qwen4_vision_hf_forward",
]
