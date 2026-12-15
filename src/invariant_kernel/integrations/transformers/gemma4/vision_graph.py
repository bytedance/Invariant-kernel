# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Invocation-scoped frozen vision encoder capture with native arithmetic.

FSDP owns FP32 Parameters and their BF16 materialization. Graphs only reference
that materialization within this scope and are released before it is resharded.
The native mask, RoPE and dynamic pooler/output logic remain outside capture.

A capture is only valid while the materialized weights it recorded stay at the
same addresses. Native FSDP frees them on reshard, so every replay first
re-checks the residency recorded at capture and otherwise runs the original
encoder. The caller decides where capture is allowed; see
``patches/performance.py``.
"""
from contextlib import contextmanager
from types import MethodType

import torch
from torch.distributed.fsdp import FSDPModule


def _materialized_residency(encoder):
    """Addresses of the tensors a capture of this encoder would reference."""
    return tuple(
        (tensor.data_ptr(), tensor.untyped_storage().size())
        for tensor in (*encoder.parameters(), *encoder.buffers())
    )


@contextmanager
def vision_graph_scope(tower):
    if any(p.requires_grad for p in tower.parameters()):
        raise RuntimeError("Gemma vision capture requires a frozen vision tower")
    encoder = tower.encoder
    original = encoder.forward
    states = []
    for module in encoder.modules():
        if isinstance(module, FSDPModule):
            state = module._get_fsdp_state()
            groups = [(group, group.post_forward_mesh_info)
                      for group in state._fsdp_param_groups]
            states.append((module, state, state._auto_reshard_after_forward, groups))
    for module, *_ in states:
        module.set_reshard_after_forward(False, recurse=False)
    graphs = {}

    def forward(self, inputs_embeds, attention_mask, pixel_position_ids=None, **kwargs):
        from transformers.models.gemma4.modeling_gemma4 import (
            BaseModelOutputWithPast,
            create_bidirectional_mask,
        )

        if inputs_embeds.requires_grad:
            raise RuntimeError("Frozen Gemma vision capture cannot consume differentiable pixels")
        if kwargs.get("output_attentions", False) or kwargs.get("output_hidden_states", False):
            return original(inputs_embeds, attention_mask, pixel_position_ids, **kwargs)
        mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        positions = self.rotary_emb(inputs_embeds, pixel_position_ids)
        tensors = (inputs_embeds, mask, *positions, pixel_position_ids)
        key = tuple(
            None if value is None else
            (tuple(value.shape), tuple(value.stride()), value.dtype, value.device)
            for value in tensors
        )
        if key not in graphs:
            # Bound workspace for atypical image-shape mixes. The original
            # encoder executes the same provider when this local cache is full.
            if len(graphs) >= 8:
                return original(inputs_embeds, attention_mask, pixel_position_ids, **kwargs)
            for module, *_ in states:
                module.unshard()
            buffers = tuple(None if value is None else value.clone() for value in tensors)

            def loop():
                hidden, block_mask, cos, sin, ids = buffers
                for layer in self.layers[:self.config.num_hidden_layers]:
                    # Native FSDP has already materialized the frozen weights.
                    # Calling forward directly excludes its collective/state
                    # hooks from the captured region; no arithmetic is replaced.
                    hidden = layer.forward(
                        hidden,
                        attention_mask=block_mask,
                        position_embeddings=(cos, sin),
                        position_ids=ids,
                        **kwargs,
                    )
                return hidden

            device = inputs_embeds.device
            cur_stream = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(cur_stream)
            for buf in buffers:
                if buf is not None and buf.is_cuda:
                    buf.record_stream(stream)
            warm = None
            try:
                with torch.cuda.stream(stream):
                    warm = loop()
            finally:
                cur_stream.wait_stream(stream)
                if warm is not None and warm.is_cuda:
                    warm.record_stream(cur_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = loop()
            if output.is_cuda:
                output.record_stream(cur_stream)
            graphs[key] = (buffers, graph, output, _materialized_residency(self))
            del warm
        buffers, graph, output, residency = graphs[key]
        if _materialized_residency(self) != residency:
            # Native FSDP moved or freed the materialization this graph
            # references (its root post-backward callback reshards groups that
            # ran forward without a backward). Drop the stale capture and let
            # the original encoder run its own collectives.
            del graphs[key]
            return original(inputs_embeds, attention_mask, pixel_position_ids, **kwargs)
        for destination, source in zip(buffers, tensors):
            if destination is not None:
                destination.copy_(source)
        graph.replay()
        return BaseModelOutputWithPast(last_hidden_state=output)

    encoder.forward = MethodType(forward, encoder)
    try:
        yield
    finally:
        encoder.forward = original
        torch.cuda.synchronize()
        graphs.clear()
        for module, state, auto_reshard, groups in reversed(states):
            module.reshard()
            state._auto_reshard_after_forward = auto_reshard
            for group, mesh_info in groups:
                group.post_forward_mesh_info = mesh_info
