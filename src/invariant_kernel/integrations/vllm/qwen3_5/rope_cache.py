# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Checkpoint-free RoPE tables made with the candidate's eager arithmetic.

The table is shared by the full-attention layers of one model. It stores the
already rounded BF16 values; lookup only moves bytes. Rotation remains the
qualified operator, including its existing cast and multiplication order.
"""

import torch


@torch.no_grad()
def make_rope_cache(inv_freq: torch.Tensor, max_positions: int):
    positions = torch.arange(max_positions, device=inv_freq.device, dtype=torch.float32)
    frequencies = torch.outer(positions, inv_freq.float())
    embedding = torch.cat((frequencies, frequencies), dim=-1)
    width = inv_freq.numel()
    table = torch.cat((embedding.cos().to(torch.bfloat16)[:, :width],
                       embedding.sin().to(torch.bfloat16)[:, :width]), dim=-1)
    # Store the native half-width cos/sin layout, duplicate only during lookup.
    columns = torch.arange(width * 4, device=table.device, dtype=torch.long)
    axes = columns.remainder(inv_freq.numel()).remainder(3)
    columns = columns.remainder(width) + (columns // (width * 2)) * width
    return table, axes, columns


@torch.no_grad()
def refresh_model_rope_cache(model):
    """Build once at construction/post-load, preserving captured storage on reload."""
    layers = [layer.self_attn for layer in model.layers
              if layer.layer_type == "full_attention"]
    if not layers:
        return
    first = layers[0]
    for layer in layers[1:]:
        if not torch.equal(layer.inv_freq, first.inv_freq):
            raise RuntimeError("Qwen3.5 full-attention RoPE frequencies differ")
    values = make_rope_cache(first.inv_freq, model._rope_max_positions)
    for name, value in zip(("_rope_table", "_rope_axes", "_rope_columns"), values):
        old = getattr(first, name, None)
        if old is not None and old.device == value.device and old.dtype == value.dtype:
            old.copy_(value)
            value = old
        for layer in layers:
            layer.register_buffer(name, value, persistent=False)
