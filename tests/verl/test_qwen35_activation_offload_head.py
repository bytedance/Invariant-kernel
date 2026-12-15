# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""veRL activation offload on Qwen3.5 must group by the text decoder layers only.

Real veRL ``enable_activation_offloading`` on a single-rank FSDP2 toy with the
candidate's module shape: frozen vision blocks that a text batch never calls,
an embedding, decoder layers, and a separately sharded ``lm_head`` whose scoring
forward (an instance attribute, as ``chunked_output`` installs it) returns a
dict of log-probs.
"""

import os
import socket
from types import MethodType

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="FSDP2 toy needs CUDA")


class _Layer(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = torch.nn.Linear(width, width)

    def forward(self, hidden_states):
        return hidden_states + torch.tanh(self.proj(hidden_states))


class _Head(torch.nn.Module):
    def __init__(self, width, vocab):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab, width) * 0.1)

    def forward(self, hidden_states):
        return hidden_states @ self.weight.t()


def _scoring_forward(self, hidden_states, labels):
    logits = hidden_states @ self.weight.t()
    return {"log_probs": torch.log_softmax(logits.float(), -1).gather(-1, labels[..., None])[..., 0]}


class _Toy(torch.nn.Module):
    def __init__(self, width=32, vocab=64, layers=3, vision=2):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = torch.nn.ModuleList(_Layer(width) for _ in range(vision))
        self.model.visual.requires_grad_(False)
        self.model.language_model = torch.nn.Module()
        text = self.model.language_model
        text.embed_tokens = torch.nn.Embedding(vocab, width)
        text.layers = torch.nn.ModuleList(_Layer(width) for _ in range(layers))
        self.lm_head = _Head(width, vocab)
        head = self.lm_head
        head._qwen35_dense_head_forward = head.forward
        head.forward = MethodType(_scoring_forward, head)
        self._qwen35_chunked_output_installed = True

    def forward(self, ids):
        text = self.model.language_model
        hidden = text.embed_tokens(ids)
        for layer in text.layers:
            hidden = layer(hidden)
        return self.lm_head(hidden, ids)


@pytest.fixture(scope="module")
def dist():
    import torch.distributed as td

    if not td.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(0)
        td.init_process_group("nccl", rank=0, world_size=1)
    yield
    td.destroy_process_group()


def _build():
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(0)
    model = _Toy().cuda()
    text = model.model.language_model
    for module in [*model.model.visual, text.embed_tokens, *text.layers, model.lm_head]:
        fully_shard(module)
    fully_shard(model)
    model.train()
    return model


def _step(model):
    ids = torch.randint(0, 64, (2, 8), device="cuda")
    loss = -model(ids)["log_probs"].mean()
    loss.backward()
    grads = [layer.proj.weight.grad for layer in model.model.language_model.layers]
    model.zero_grad(set_to_none=True)
    return grads


def test_stock_offload_breaks_the_scoring_head(dist):
    from verl.utils.activation_offload import enable_activation_offloading

    model = _build()
    enable_activation_offloading(model, "fsdp2", enable_ckpt=True)
    with pytest.raises(RuntimeError, match="does not require grad"):
        _step(model)


def test_patched_offload_keeps_head_gradients(dist):
    from verl.workers.engine.fsdp import transformer_impl

    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import (
        _patch_verl_qwen35_activation_offload,
    )

    original = transformer_impl.enable_activation_offloading
    try:
        _patch_verl_qwen35_activation_offload()
        _patch_verl_qwen35_activation_offload()  # idempotent
        model = _build()
        transformer_impl.enable_activation_offloading(model, "fsdp2", True)
        assert model.lm_head.forward.__func__ is _scoring_forward
        assert all(block.forward.__func__ is _Layer.forward for block in model.model.visual)
        assert all(layer.forward.__func__ is not _Layer.forward
                   for layer in model.model.language_model.layers)
        for _ in range(3):  # a second micro-batch needs balanced offload group commits
            grads = _step(model)
            assert all(g is not None and torch.isfinite(g.full_tensor()).all() for g in grads)
    finally:
        transformer_impl.enable_activation_offloading = original
