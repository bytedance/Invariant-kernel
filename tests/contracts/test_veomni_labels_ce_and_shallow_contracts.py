# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU anti-regression contracts for bounded-memory VeOmni CE & shallow 4L-6L sweeps.

Covers ``#403`` P0-3, P0-4, and P0-5 strictly on CPU with zero GPU allocation:
1. ``VeOmniInkling2ForCausalLM.forward(labels=...)`` / ``_chunked_softcapped_ce_loss`` /
   ``_chunked_softcapped_log_probs`` retain ``< 64 MiB`` (actually ``0 B``) of vocab-sized
   saved tensors under autograd at ``T=16,384``, cross FSDP2 ``self.lm_head`` once, and
   match exact PyTorch softcapped CE loss & gradients.
2. ``GlmMoeDsaForCausalLM.forward(labels=...)`` (VeOmni GLM-5.3 hook) returns
   ``logits=None``, retains ``< 64 MiB`` (actually ``0 B``) of vocab-sized saved tensors
   under autograd at ``T=16,384``, crosses FSDP2 ``self.lm_head`` once, and matches exact
   PyTorch CE loss & gradients.
3. ``DeepseekV41TextConfig`` filters ``engram_layer_ids < num_hidden_layers`` (and
   ``engram_num_embeddings`` in lockstep) cleanly across shallow depths.
4. ``tools/bench_veomni_train_standalone.py --num-hidden-layers 4`` (and ``6``) truncates
   all 7 model profiles proportionally (including Gemma 4 shallow meta-module contract swap,
   DeepSeek-V4.1 ``compress_ratios`` + ``engram_layer_ids``, GLM-5 ``first_k_dense_replace``,
   Inkling-2 ``layer_types`` + ``local_layer_ids``, and Qwen3.5/3.8/4-35B ``layer_types`` +
   ``ple_layer_ids``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools import bench_veomni_train_standalone as bench

_MAX_ALLOWED_SAVED_VOCAB_BYTES = 64 * 1024 * 1024


def _capture_vocab_saved_bytes(
    fn,
    *,
    vocab_size: int,
    exclude_param_ptrs: set[int],
) -> tuple[Any, int, int]:
    """Run ``fn()`` under ``saved_tensors_hooks`` and measure vocab-sized activation bytes saved.

    Returns ``(result, unique_vocab_bytes, total_vocab_bytes)`` across all non-parameter
    tensors saved for backward whose shape carries a vocabulary dimension (``>= vocab_size``).
    """
    seen: dict[tuple[int, int], int] = {}
    total_bytes = 0

    def _pack(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal total_bytes
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        ptr = int(tensor.data_ptr())
        if (
            ptr not in exclude_param_ptrs
            and tensor.ndim >= 2
            and any(int(dim) >= vocab_size for dim in tensor.shape)
        ):
            seen[(ptr, nbytes)] = nbytes
            total_bytes += nbytes
        return tensor

    def _unpack(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        out = fn()
    return out, sum(seen.values()), total_bytes


# ---------------------------------------------------------------------------
# 1. P0-3: Inkling-2 Bounded-Memory Softcapped CE & Log-Probs + Single Head Call
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_inkling2_causal_lm_labels_ce_bounded_saved_memory_single_head_call_and_exact_grads_cpu() -> None:
    """Inkling-2 ``labels`` CE retains < 64 MiB vocab activations at T=16,384, crosses lm_head once, & matches PyTorch."""
    pytest.importorskip("transformers")
    from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap

    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        install_chunked_output,
    )
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        _build_veomni_inkling2_classes,
        _chunked_softcapped_ce_loss,
        _chunked_softcapped_log_probs,
        _install_veomni_inkling2_head_scoring_hook,
    )

    veomni_cls = _build_veomni_inkling2_classes()["Inkling2ForCausalLM"]

    # 1a. Large-T (T=16,384, V=16,384, 8 chunks of 2048) memory & single-FSDP-crossing contract
    #     across BOTH native VeOmniInkling2ForCausalLM AND invariant install_chunked_output.
    t_large = 16_384
    v_large = 16_384
    h_small = 8
    torch.manual_seed(17)
    hidden_large = torch.randn((1, t_large, h_small), dtype=torch.float32, requires_grad=True)
    labels_large = torch.randint(0, v_large, (1, t_large), dtype=torch.long)
    labels_large[0, ::128] = -100

    class _StubBackbone(nn.Module):
        def __init__(self, out_hidden: torch.Tensor) -> None:
            super().__init__()
            self.out_hidden = out_hidden

        def forward(self, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                last_hidden_state=self.out_hidden,
                cache=None,
                hidden_states=None,
                attentions=None,
            )

    class _LargeInkling2Harness(veomni_cls):  # type: ignore[valid-type,misc]
        def __init__(self, out_hidden: torch.Tensor) -> None:
            nn.Module.__init__(self)
            self.config = SimpleNamespace(
                vocab_size=v_large,
                unpadded_vocab_size=v_large,
                final_logit_softcapping=30.0,
            )
            self.model = _StubBackbone(out_hidden)
            self.lm_head = nn.Linear(h_small, v_large, bias=False, dtype=torch.float32)
            self.logit_softcap = Inkling2Softcap(30.0)
            _install_veomni_inkling2_head_scoring_hook(self)

    for with_invariant_head in (False, True):
        h_in = hidden_large.detach().clone().requires_grad_(True)
        harness = _LargeInkling2Harness(h_in)
        if with_invariant_head:
            install_chunked_output(harness)

        head_calls = 0

        def _count_head_pre_hook(_mod: nn.Module, _inp: Any) -> None:
            nonlocal head_calls
            head_calls += 1

        handle = harness.lm_head.register_forward_pre_hook(_count_head_pre_hook)
        try:
            out, uniq_bytes, tot_bytes = _capture_vocab_saved_bytes(
                lambda: harness(input_ids=labels_large, labels=labels_large),
                vocab_size=v_large,
                exclude_param_ptrs={int(harness.lm_head.weight.data_ptr())},
            )
        finally:
            handle.remove()

        assert out.logits is None, "Inkling-2 labels forward must not materialize full [T, V] logits"
        assert out.loss is not None and torch.isfinite(out.loss)
        assert head_calls == 1, (
            f"Inkling-2 labels forward must cross FSDP2 lm_head once, got {head_calls} calls "
            f"(with_invariant_head={with_invariant_head})"
        )
        assert uniq_bytes < _MAX_ALLOWED_SAVED_VOCAB_BYTES and tot_bytes == 0, (
            f"Inkling-2 labels forward retained vocab-sized saved tensors: "
            f"unique={uniq_bytes}, total={tot_bytes} bytes (with_invariant_head={with_invariant_head})"
        )
        out.loss.backward()
        assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
        assert float(h_in.grad.abs().max()) > 0.0
        assert harness.lm_head.weight.grad is not None and torch.isfinite(harness.lm_head.weight.grad).all()
        assert float(harness.lm_head.weight.grad.abs().max()) > 0.0

    # 1b. Exact PyTorch CE loss & gradient parity on real tiny VeOmniInkling2ForCausalLM
    #     (labels, shift_labels, return_log_probs, and all-ignored batch).
    tiny_cfg = Inkling2TextConfig(
        vocab_size=96,
        unpadded_vocab_size=88,
        hidden_size=32,
        num_hidden_layers=2,
        n_layers_per_attn_res_block=2,
        layer_types=["hybrid_sliding", "hybrid"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=8,
        rel_extent=8,
        d_rel=4,
        conv_kernel_size=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        final_logit_softcapping=30.0,
        use_cache=False,
    )
    tiny_cfg._attn_implementation = "eager"

    torch.manual_seed(23)
    model_chunk = veomni_cls(tiny_cfg).train()
    torch.manual_seed(23)
    model_ref = veomni_cls(tiny_cfg).train()

    input_ids = torch.randint(0, 88, (2, 13), dtype=torch.long)
    labels = input_ids.clone()
    labels[0, 3] = -100
    labels[1, 0] = -100
    labels[1, 7] = -100

    # Dense PyTorch reference through backbone + lm_head + softcap + F.cross_entropy
    ref_out = model_ref(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
    loss_ref = F.cross_entropy(
        ref_out.logits[:, :-1, :].reshape(-1, 88).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    # Chunked VeOmniInkling2ForCausalLM.forward(labels=...)
    call_log: list[int] = []
    h_pre = model_chunk.lm_head.register_forward_pre_hook(lambda _m, _i: call_log.append(1))
    try:
        chunk_out = model_chunk(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=labels,
        )
    finally:
        h_pre.remove()

    assert len(call_log) == 1
    assert chunk_out.logits is None
    assert torch.allclose(chunk_out.loss, loss_ref, atol=1e-6, rtol=1e-6)
    chunk_out.loss.backward()
    assert torch.allclose(
        model_chunk.lm_head.weight.grad,
        model_ref.lm_head.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        model_chunk.model.embed_tokens.weight.grad,
        model_ref.model.embed_tokens.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )

    # Verify _chunked_softcapped_log_probs under autograd also retains 0 B vocab tensors & exact grads.
    torch.manual_seed(31)
    h_lp = torch.randn((1, 25, 16), dtype=torch.float32, requires_grad=True)
    h_lp_ref = h_lp.detach().clone().requires_grad_(True)
    head_lp = nn.Linear(16, 48, bias=False, dtype=torch.float32)
    head_lp_ref = nn.Linear(16, 48, bias=False, dtype=torch.float32)
    head_lp_ref.weight.data.copy_(head_lp.weight.data)
    shift_lbl = torch.randint(0, 48, (1, 25), dtype=torch.long)
    shift_lbl[0, [0, 5, 19]] = -100

    (lp_out, ent_out), lp_uniq, lp_tot = _capture_vocab_saved_bytes(
        lambda: _chunked_softcapped_log_probs(
            h_lp,
            head_lp,
            30.0,
            shift_labels=shift_lbl,
            compute_entropy=True,
            chunk_size=6,
        ),
        vocab_size=48,
        exclude_param_ptrs={int(head_lp.weight.data_ptr())},
    )
    assert lp_uniq == 0 and lp_tot == 0
    logits_lp_ref = torch.tanh(head_lp_ref(h_lp_ref).float() / 30.0) * 30.0
    log_p_ref = F.log_softmax(logits_lp_ref, dim=-1)
    valid_mask = shift_lbl != -100
    lp_ref = torch.where(
        valid_mask,
        log_p_ref.gather(-1, shift_lbl.clamp(min=0).unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(lp_out),
    )
    ent_ref = torch.where(
        valid_mask,
        -(log_p_ref.exp() * log_p_ref).sum(dim=-1),
        torch.zeros_like(ent_out),
    )
    assert torch.allclose(lp_out, lp_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ent_out, ent_ref, atol=1e-6, rtol=1e-6)
    (lp_out.sum() + 0.1 * ent_out.sum()).backward()
    (lp_ref.sum() + 0.1 * ent_ref.sum()).backward()
    assert torch.allclose(h_lp.grad, h_lp_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(head_lp.weight.grad, head_lp_ref.weight.grad, atol=1e-5, rtol=1e-5)

    # All-ignored CE loss returns exact 0.0 and backward succeeds cleanly.
    h_ign = torch.randn((1, 8, 16), dtype=torch.float32, requires_grad=True)
    loss_ign = _chunked_softcapped_ce_loss(
        h_ign,
        head_lp,
        30.0,
        shift_labels=torch.full((1, 8), -100, dtype=torch.long),
        chunk_size=4,
    )
    assert float(loss_ign.detach()) == 0.0 and torch.isfinite(loss_ign)
    loss_ign.backward()
    assert h_ign.grad is not None and torch.equal(h_ign.grad, torch.zeros_like(h_ign))


@pytest.mark.contract
def test_inkling2_veomni_invariant_labels_hook_bounded_memory_single_head_call_and_exact_grads_cpu() -> None:
    """``_install_inkling2_veomni_causal_lm_labels_hook`` retains 0 B vocab tensors, crosses lm_head once, & matches PyTorch."""
    pytest.importorskip("transformers")
    from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap

    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        ScoringRequest as Inkling2ScoringRequest,
        install_chunked_output,
    )
    from invariant_kernel.integrations.veomni.inkling2 import (
        _install_inkling2_veomni_causal_lm_labels_hook,
        install_inkling2_veomni_forward,
    )
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        _build_veomni_inkling2_classes,
        _score_flat_hidden_with_lm_head,
    )

    # Anti-regression AST/source guard: labels hook must delegate to _chunked_softcapped_ce_loss
    # and never materialize full self.lm_head(hidden_states...) or call self.loss_function(...).
    inkling2_src = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "invariant_kernel"
        / "integrations"
        / "veomni"
        / "inkling2.py"
    ).read_text(encoding="utf-8")
    hook_block = inkling2_src.split(
        "def _install_inkling2_veomni_causal_lm_labels_hook", 1
    )[1].split("def install_inkling2_veomni_forward", 1)[0]
    assert "_chunked_softcapped_ce_loss(" in hook_block
    assert "self.lm_head(" not in hook_block
    assert "self.loss_function(" not in hook_block
    assert ".item()" not in hook_block

    # 1c. Large-T (T=16,384, V=16,384, 8 chunks of 2048) memory & single-FSDP-crossing contract
    #     across all 3 hook installation modes: labels_hook only, labels_hook->chunked_output
    #     (exact install_inkling2_veomni_forward order), and chunked_output->labels_hook.
    t_large = 16_384
    v_large = 16_384
    h_small = 8
    torch.manual_seed(29)
    labels_large = torch.randint(0, v_large, (1, t_large), dtype=torch.long)
    labels_large[0, ::113] = -100

    class _StubInkling2Backbone(nn.Module):
        def __init__(self, out_hidden: torch.Tensor) -> None:
            super().__init__()
            self.out_hidden = out_hidden
            self.seen_kwargs: dict[str, Any] = {}

        def forward(self, **kwargs: Any) -> SimpleNamespace:
            self.seen_kwargs = dict(kwargs)
            return SimpleNamespace(
                last_hidden_state=self.out_hidden,
                cache=None,
                hidden_states=None,
                attentions=None,
            )

    class _LargeInkling2HookHarness(nn.Module):
        def __init__(self, out_hidden: torch.Tensor) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                vocab_size=v_large,
                unpadded_vocab_size=v_large,
                final_logit_softcapping=30.0,
            )
            self.model = _StubInkling2Backbone(out_hidden)
            self.lm_head = nn.Linear(h_small, v_large, bias=False, dtype=torch.float32)
            self.logit_softcap = Inkling2Softcap(30.0)

        def forward(self, **_kwargs: Any) -> SimpleNamespace:
            raise AssertionError("labels=None fallback should not run when labels/shift_labels is set")

    for mode in ("labels_only", "labels_then_chunked", "chunked_then_labels"):
        h_in = torch.randn((1, t_large, h_small), dtype=torch.float32, requires_grad=True)
        harness = _LargeInkling2HookHarness(h_in)
        if mode == "labels_only":
            _install_inkling2_veomni_causal_lm_labels_hook(harness)
        elif mode == "labels_then_chunked":
            _install_inkling2_veomni_causal_lm_labels_hook(harness)
            install_chunked_output(harness)
        else:
            install_chunked_output(harness)
            _install_inkling2_veomni_causal_lm_labels_hook(harness)

        head_calls: list[int] = []
        handle = harness.lm_head.register_forward_pre_hook(lambda _m, _i: head_calls.append(1))
        try:
            out, uniq_bytes, tot_bytes = _capture_vocab_saved_bytes(
                lambda: harness(
                    input_ids=labels_large,
                    labels=labels_large,
                    ignore_index=-100,
                ),
                vocab_size=v_large,
                exclude_param_ptrs={int(harness.lm_head.weight.data_ptr())},
            )
        finally:
            handle.remove()

        assert out.logits is None, f"{mode}: must not materialize full [T, V] logits"
        assert out.loss is not None and torch.isfinite(out.loss)
        assert "ignore_index" not in harness.model.seen_kwargs
        assert "num_items_in_batch" not in harness.model.seen_kwargs
        assert len(head_calls) == 1, (
            f"{mode}: Inkling-2 labels hook must cross FSDP2 lm_head once, got {len(head_calls)}"
        )
        assert uniq_bytes < _MAX_ALLOWED_SAVED_VOCAB_BYTES and tot_bytes == 0, (
            f"{mode}: retained vocab-sized saved tensors: unique={uniq_bytes}, total={tot_bytes}"
        )
        out.loss.backward()
        assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
        assert float(h_in.grad.abs().max()) > 0.0
        assert harness.lm_head.weight.grad is not None and torch.isfinite(harness.lm_head.weight.grad).all()
        assert float(harness.lm_head.weight.grad.abs().max()) > 0.0

    # 1d. End-to-end invariant_veomni Inkling-2 (install_inkling2_veomni_forward) exact CE + grads
    #     parity for labels, shift_labels, num_items_in_batch, and all-ignored batch.
    veomni_cls = _build_veomni_inkling2_classes()["Inkling2ForCausalLM"]
    tiny_cfg = Inkling2TextConfig(
        vocab_size=96,
        unpadded_vocab_size=88,
        hidden_size=32,
        num_hidden_layers=2,
        n_layers_per_attn_res_block=2,
        layer_types=["hybrid_sliding", "hybrid"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=8,
        rel_extent=8,
        d_rel=4,
        conv_kernel_size=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        final_logit_softcapping=30.0,
        use_cache=False,
    )
    tiny_cfg._attn_implementation = "eager"

    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        is_inkling2_fp32_buffer_name,
        is_inkling2_fp32_param_name,
    )

    def _build_bf16_inv_inkling2(seed: int) -> nn.Module:
        torch.manual_seed(seed)
        m = veomni_cls(tiny_cfg).to(dtype=torch.bfloat16)
        with torch.no_grad():
            for name, param in m.named_parameters():
                if is_inkling2_fp32_param_name(name):
                    param.data = param.data.to(torch.float32)
            for name, buf in m.named_buffers():
                if is_inkling2_fp32_buffer_name(name):
                    buf.data = buf.data.to(torch.float32)
        m.train()
        install_inkling2_veomni_forward(m, fp8_w8a8=False, strict=False)
        return m

    inv_chunk = _build_bf16_inv_inkling2(37)
    inv_ref = _build_bf16_inv_inkling2(37)

    input_ids = torch.randint(0, 88, (2, 11), dtype=torch.long)
    mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[0, 2] = -100
    labels[1, 5] = -100
    labels[1, 9] = -100

    ref_logits = inv_ref(input_ids=input_ids, attention_mask=mask).logits
    loss_ref = F.cross_entropy(
        ref_logits[:, :-1, :].reshape(-1, 88).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    inv_head_calls: list[int] = []
    h_pre = inv_chunk.lm_head.register_forward_pre_hook(lambda _m, _i: inv_head_calls.append(1))
    try:
        out_inv, inv_uniq, inv_tot = _capture_vocab_saved_bytes(
            lambda: inv_chunk(input_ids=input_ids, attention_mask=mask, labels=labels),
            vocab_size=88,
            exclude_param_ptrs={int(inv_chunk.lm_head.weight.data_ptr())},
        )
    finally:
        h_pre.remove()

    assert len(inv_head_calls) == 1
    assert out_inv.logits is None
    assert inv_uniq == 0 and inv_tot == 0
    assert torch.allclose(out_inv.loss, loss_ref, atol=1e-6, rtol=1e-6)
    out_inv.loss.backward()
    assert torch.allclose(
        inv_chunk.lm_head.weight.grad.float(),
        inv_ref.lm_head.weight.grad.float(),
        atol=1e-2,
        rtol=1e-2,
    )
    assert torch.allclose(
        inv_chunk.model.embed_tokens.weight.grad.float(),
        inv_ref.model.embed_tokens.weight.grad.float(),
        atol=1e-2,
        rtol=1e-2,
    )

    # Verify shift_labels (labels=None) + num_items_in_batch scaling & all-ignored batch.
    inv_chunk.zero_grad(set_to_none=True)
    shift_labels = F.pad(labels[:, 1:], (0, 1), value=-100)
    n_valid_tokens = int((shift_labels != -100).sum())
    shift_calls: list[int] = []
    h_shift = inv_chunk.lm_head.register_forward_pre_hook(lambda _m, _i: shift_calls.append(1))
    try:
        out_shift = inv_chunk(
            input_ids=input_ids,
            attention_mask=mask,
            shift_labels=shift_labels,
            num_items_in_batch=n_valid_tokens * 2,
        )
    finally:
        h_shift.remove()
    assert len(shift_calls) == 1
    assert out_shift.logits is None
    assert torch.allclose(out_shift.loss, loss_ref / 2.0, atol=1e-5, rtol=1e-5)
    out_shift.loss.backward()
    assert inv_chunk.lm_head.weight.grad is not None and torch.isfinite(inv_chunk.lm_head.weight.grad).all()

    inv_chunk.zero_grad(set_to_none=True)
    out_ign = inv_chunk(
        input_ids=input_ids,
        attention_mask=mask,
        labels=torch.full_like(labels, -100),
    )
    assert out_ign.logits is None and float(out_ign.loss.detach()) == 0.0

    # 1e. FSDP2 CPU-offload pre-call check: _score_flat_hidden_with_lm_head routes through
    #     lm_head(_inkling2_scoring=req) even when lm_head.weight starts offloaded before unshard.
    captured_kw: dict[str, Any] = {}

    class _FakeOffloadedInkling2Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.empty((200_058, 4_608), dtype=torch.bfloat16, device="meta")
            self.bias = None
            self._inkling2_dense_head_forward = lambda x: x
            self._inkling2_output_softcap = 30.0

        def forward(self, hidden: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
            captured_kw.update(kwargs)
            return {
                "log_probs": torch.zeros(
                    (int(kwargs["_inkling2_scoring"].labels.numel()),), dtype=torch.float32
                )
            }

    fake_head = _FakeOffloadedInkling2Head()
    req = Inkling2ScoringRequest(
        indices=torch.arange(4, dtype=torch.long),
        labels=torch.arange(4, dtype=torch.long),
        temperatures=1.0,
        calculate_entropy=False,
        chunk_size=2048,
        temperature_is_one=True,
    )
    res = _score_flat_hidden_with_lm_head(
        torch.zeros((4, 4_608), dtype=torch.bfloat16), fake_head, req, softcap=30.0
    )
    assert "_inkling2_scoring" in captured_kw and captured_kw["_inkling2_scoring"] is req
    assert tuple(res["log_probs"].shape) == (4,)


# ---------------------------------------------------------------------------
# 2. P0-4: GLM-5.3 Bounded-Memory Chunked CE (Zero [T, 154880] Materialization)
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_glm5_causal_lm_labels_ce_bounded_saved_memory_single_head_call_and_exact_grads_cpu() -> None:
    """GLM-5.3 ``labels`` forward retains < 64 MiB vocab activations at T=16,384, crosses lm_head once, & matches PyTorch."""
    pytest.importorskip("veomni")
    pytest.importorskip("transformers")

    from transformers import GlmMoeDsaConfig
    from veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaForCausalLM,
    )

    from invariant_kernel.integrations.transformers.glm5.chunked_output import (
        ScoringRequest as Glm5ScoringRequest,
        install_chunked_output as install_glm5_chunked_output,
    )
    from invariant_kernel.integrations.veomni.glm5 import (
        _install_glm5_veomni_causal_lm_labels_hook,
        _score_glm5_flat_hidden_with_lm_head,
        build_glm5_veomni_eager_ops_config,
        install_glm5_veomni_forward,
        patch_veomni_glm_moe_dsa_mask_abi,
        preserve_glm5_fp32_params,
    )

    # 2a. Large-T (T=16,384, V=16,384, 8 chunks of 2048) saved-tensor & single-head-call contract
    #     for both hook installation orderings (labels_hook->chunked_output and chunked_output->labels_hook).
    t_large = 16_384
    v_large = 16_384
    h_small = 8
    torch.manual_seed(41)
    labels_large = torch.randint(0, v_large, (1, t_large), dtype=torch.long)
    labels_large[0, ::97] = -100

    class _StubGlmBackbone(nn.Module):
        def __init__(self, out_hidden: torch.Tensor) -> None:
            super().__init__()
            self.out_hidden = out_hidden

        def forward(self, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                last_hidden_state=self.out_hidden,
                past_key_values=None,
                hidden_states=None,
                attentions=None,
            )

    class _LargeGlm5Harness(nn.Module):
        def __init__(self, out_hidden: torch.Tensor) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=v_large)
            self.model = _StubGlmBackbone(out_hidden)
            self.lm_head = nn.Linear(h_small, v_large, bias=False, dtype=torch.float32)

        def forward(self, **_kwargs: Any) -> SimpleNamespace:
            raise AssertionError("labels=None fallback should not run when labels is provided")

    for install_chunked_first in (False, True):
        h_in = torch.randn((1, t_large, h_small), dtype=torch.float32, requires_grad=True)
        harness = _LargeGlm5Harness(h_in)
        if install_chunked_first:
            install_glm5_chunked_output(harness)
            _install_glm5_veomni_causal_lm_labels_hook(harness)
        else:
            _install_glm5_veomni_causal_lm_labels_hook(harness)
            install_glm5_chunked_output(harness)

        head_calls: list[int] = []
        handle = harness.lm_head.register_forward_pre_hook(lambda _m, _i: head_calls.append(1))
        try:
            out, uniq_bytes, tot_bytes = _capture_vocab_saved_bytes(
                lambda: harness(input_ids=labels_large, labels=labels_large),
                vocab_size=v_large,
                exclude_param_ptrs={int(harness.lm_head.weight.data_ptr())},
            )
        finally:
            handle.remove()

        assert out.logits is None, "GLM-5.3 labels forward must not materialize full [T, V] logits"
        assert out.loss is not None and torch.isfinite(out.loss)
        assert len(head_calls) == 1, (
            f"GLM-5.3 labels forward must cross FSDP2 lm_head once, got {len(head_calls)}"
        )
        assert uniq_bytes < _MAX_ALLOWED_SAVED_VOCAB_BYTES and tot_bytes == 0, (
            f"GLM-5.3 labels forward retained vocab-sized saved tensors: "
            f"unique={uniq_bytes}, total={tot_bytes} bytes"
        )
        out.loss.backward()
        assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
        assert float(h_in.grad.abs().max()) > 0.0
        assert harness.lm_head.weight.grad is not None and torch.isfinite(harness.lm_head.weight.grad).all()
        assert float(harness.lm_head.weight.grad.abs().max()) > 0.0

    # 2b. End-to-end tiny VeOmni GlmMoeDsaForCausalLM parity against exact PyTorch CE + grads.
    patch_veomni_glm_moe_dsa_mask_abi()
    cfg = GlmMoeDsaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse"],
        indexer_types=["full", "shared"],
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"},
        tie_word_embeddings=False,
        use_cache=False,
    )
    cfg.ops_implementation = build_glm5_veomni_eager_ops_config()
    cfg._attn_implementation = "sdpa"

    torch.manual_seed(55)
    inv_chunk = GlmMoeDsaForCausalLM(cfg)
    preserve_glm5_fp32_params(inv_chunk)
    inv_chunk = inv_chunk.to(dtype=torch.float32)
    install_glm5_veomni_forward(inv_chunk, fp8_w8a8=False, strict=False)
    inv_chunk.train()

    torch.manual_seed(55)
    inv_ref = GlmMoeDsaForCausalLM(cfg)
    preserve_glm5_fp32_params(inv_ref)
    inv_ref = inv_ref.to(dtype=torch.float32)
    install_glm5_veomni_forward(inv_ref, fp8_w8a8=False, strict=False)
    inv_ref.train()

    ids = torch.tensor([[1, 5, 9, 12, 3, 7, 15, 22]], dtype=torch.long)
    mask = torch.ones_like(ids)
    labels = ids.clone()
    labels[0, 3] = -100
    labels[0, 6] = -100

    # Exact dense PyTorch CE reference from inv_ref(labels=None).logits
    ref_logits = inv_ref(input_ids=ids, attention_mask=mask).logits
    loss_ref = F.cross_entropy(
        ref_logits[:, :-1, :].reshape(-1, 64).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    glm_head_calls: list[int] = []
    h_glm = inv_chunk.lm_head.register_forward_pre_hook(lambda _m, _i: glm_head_calls.append(1))
    try:
        out_chunk = inv_chunk(input_ids=ids, attention_mask=mask, labels=labels)
    finally:
        h_glm.remove()

    assert len(glm_head_calls) == 1
    assert out_chunk.logits is None
    assert out_chunk.loss is not None
    assert torch.allclose(out_chunk.loss, loss_ref, atol=1e-5, rtol=1e-5)
    out_chunk.loss.backward()
    assert torch.allclose(
        inv_chunk.lm_head.weight.grad,
        inv_ref.lm_head.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        inv_chunk.model.embed_tokens.weight.grad,
        inv_ref.model.embed_tokens.weight.grad,
        atol=1e-4,
        rtol=1e-4,
    )

    # All-ignored labels yields exact 0.0 without NaN.
    inv_chunk.zero_grad(set_to_none=True)
    out_ign = inv_chunk(
        input_ids=ids,
        attention_mask=mask,
        labels=torch.full_like(labels, -100),
    )
    assert out_ign.logits is None and float(out_ign.loss.detach()) == 0.0

    # 2c. Verify FSDP2 CPU-offload pre-call check routes through lm_head(_glm5_scoring=req)
    #     even when lm_head.weight starts on CPU prior to FSDP2 unshard onto CUDA.
    captured_kw: dict[str, Any] = {}

    class _FakeOffloadedHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Small tensor pretending to have global shape (154880, 6144) on CPU before FSDP2 unshard.
            self.weight = SimpleNamespace(
                shape=(154_880, 6_144),
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            self.bias = None
            self._glm5_dense_head_forward = lambda x: x

        def forward(self, hidden: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
            captured_kw.update(kwargs)
            return {"log_probs": torch.zeros((int(kwargs["_glm5_scoring"].labels.numel()),), dtype=torch.float32)}

    class _FakeCudaFlat(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    fake_head = _FakeOffloadedHead()
    fake_head.weight = torch.empty((0,), dtype=torch.float32)  # type: ignore[assignment]
    # Use a real meta tensor on CPU with exact (154880, 6144) shape to exercise isinstance(..., Tensor).
    fake_head.weight = torch.empty((154_880, 6_144), dtype=torch.float32, device="meta")  # type: ignore[assignment]

    from invariant_kernel.kernels.common import arch as arch_mod

    orig_is_sm100 = arch_mod.is_sm100
    arch_mod.is_sm100 = lambda _dev=None: True  # type: ignore[assignment]
    try:
        fake_h = torch.empty((4, 6_144), dtype=torch.bfloat16).as_subclass(_FakeCudaFlat)
        req = Glm5ScoringRequest(
            indices=torch.arange(4, dtype=torch.long),
            labels=torch.arange(4, dtype=torch.long),
            temperatures=1.0,
            calculate_entropy=False,
            chunk_size=2048,
            temperature_is_one=True,
        )
        res = _score_glm5_flat_hidden_with_lm_head(fake_h, fake_head, req)
    finally:
        arch_mod.is_sm100 = orig_is_sm100

    assert "_glm5_scoring" in captured_kw and captured_kw["_glm5_scoring"] is req
    assert tuple(res["log_probs"].shape) == (4,)


# ---------------------------------------------------------------------------
# 3. P0-5 Part A: DeepSeek-V4.1 Config Engram Layer Filter (< num_hidden_layers)
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_deepseek_v41_text_config_filters_engram_layer_ids_and_embeddings_lockstep_cpu() -> None:
    """DeepseekV41TextConfig filters engram_layer_ids < num_hidden_layers and engram_num_embeddings in lockstep."""
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DSV41_ENGRAM_NUM_EMBEDDINGS,
        DeepseekV41TextConfig,
        _resolve_engram_layout,
    )

    for n_layers, expected_ids in (
        (1, []),
        (4, [1]),
        (6, [1]),
        (14, [1]),
        (15, [1, 14]),
        (40, [1, 14]),
    ):
        cfg = DeepseekV41TextConfig(num_hidden_layers=n_layers)
        assert cfg.engram_layer_ids == expected_ids, f"n_layers={n_layers}"
        assert len(cfg.engram_num_embeddings) == len(expected_ids), f"n_layers={n_layers}"
        assert cfg.engram_num_embeddings == list(DSV41_ENGRAM_NUM_EMBEDDINGS[: len(expected_ids)])
        layout = _resolve_engram_layout(cfg)
        if not expected_ids:
            assert layout is None
        else:
            assert layout is not None
            assert layout.layer_ids == tuple(expected_ids)


# ---------------------------------------------------------------------------
# 4. P0-5 Part B: Shallow --num-hidden-layers Auto-Truncation Across All 7 Profiles
# ---------------------------------------------------------------------------


def _full_profile_configs() -> dict[str, dict[str, Any]]:
    """Return realistic full-depth config.json dictionaries for all 7 supported model profiles."""
    return {
        "gemma4": {
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 2816,
                "intermediate_size": 2112,
                "num_hidden_layers": 30,
                "layer_types": [
                    "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
                    for i in range(30)
                ],
                "per_layer_config": {
                    f"{i:02d}": {"head_dim": 512} for i in (5, 11, 17, 23, 29)
                },
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 256,
                "global_head_dim": 512,
                "num_global_key_value_heads": 2,
                "attention_k_eq_v": True,
                "sliding_window": 1024,
                "enable_moe_block": True,
                "num_experts": 128,
                "top_k_experts": 8,
                "moe_intermediate_size": 704,
                "vocab_size": 262144,
            },
        },
        "qwen35": {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                    for i in range(40)
                ],
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "attn_output_gate": True,
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "vocab_size": 248320,
            },
        },
        "qwen38": {
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "num_hidden_layers": 48,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                    for i in range(48)
                ],
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "output_gate_type": "sigmoid",
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_num_value_heads": 48,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "hc_count": 4,
                "hc_lowrank": 320,
                "ple_layer_ids": [2, 14, 26, 38],
                "ple_embed_dim": 2560,
                "ple_conv_kernel_size": 4,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "vocab_size": 248320,
            },
        },
        "qwen4_35b": {
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                    for i in range(40)
                ],
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "output_gate_type": "sigmoid",
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "hc_count": 4,
                "hc_lowrank": 256,
                "ple_layer_ids": [2],
                "ple_embed_dim": 2048,
                "ple_conv_kernel_size": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "vocab_size": 248320,
            },
        },
        "glm5": {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 78,
            "first_k_dense_replace": 3,
            "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
            "layer_types": ["indexed_attention"] * 78,
            "indexer_types": ["full"] * 21 + ["shared"] * 57,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "n_group": 1,
            "topk_group": 1,
            "routed_scaling_factor": 2.5,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "kv_lora_rank": 512,
            "q_lora_rank": 2048,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "vocab_size": 154880,
        },
        "inkling2": {
            "model_type": "inkling2",
            "text_config": {
                "model_type": "inkling2_text",
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "hidden_size": 4608,
                "num_hidden_layers": 48,
                "n_layers_per_attn_res_block": 6,
                "local_layer_ids": [i for i in range(48) if (i + 1) % 6 != 0],
                "num_attention_heads": 48,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "swa_num_attention_heads": 48,
                "swa_num_key_value_heads": 8,
                "swa_head_dim": 128,
                "sliding_window_size": 1024,
                "rel_extent": 256,
                "d_rel": 16,
                "n_routed_experts": 384,
                "num_local_experts": 384,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2304,
                "intermediate_size": 2304,
            },
        },
        "deepseek_v41": {
            "model_type": "deepseek_v41",
            "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "n_routed_experts": 384,
                "n_shared_experts": 1,
                "num_experts_per_tok": 6,
                "moe_intermediate_size": 2304,
                "sliding_window": 128,
                "index_topk": 512,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 8,
                "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
                "kv_source_layer_ids": [2, 8, 14, 20],
                "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
                "candidate_source_layer_id": 20,
                "hc_mult": 4,
                "engram_layer_ids": [1, 14],
                "engram_num_embeddings": [12928000, 12928000],
                "engram_max_ngram_size": 4,
                "engram_n_heads": 8,
                "engram_head_dim": 256,
            },
        },
    }


@pytest.mark.contract
def test_bench_veomni_shallow_num_hidden_layers_all_7_profiles_and_gemma4_meta_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--num-hidden-layers 4`` (and 6) cleanly truncates all 7 profiles, dry-runs, and builds shallow Gemma 4."""
    full_cfgs = _full_profile_configs()
    assert set(full_cfgs.keys()) == set(bench.VALID_MODEL_PROFILES)
    parser = bench.build_parser()

    for profile, raw_cfg in full_cfgs.items():
        ckpt = tmp_path / f"ckpt_{profile}"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

        # 4L & 6L truncation + dry-run plan for every profile
        for target_l in (4, 6):
            trunc = bench.truncate_model_config_for_shallow_layers(
                raw_cfg, target_l, model_profile=profile
            )
            tc = trunc["text_config"] if "text_config" in trunc else trunc
            assert tc["num_hidden_layers"] == target_l, (profile, target_l)

            args = parser.parse_args(
                [
                    "--model",
                    str(ckpt),
                    "--model-profile",
                    profile,
                    "--arm",
                    "invariant_veomni",
                    "--gpus",
                    "0,1,2,3,4,5,6,7",
                    "--seq-len",
                    "4096",
                    "--tokens-per-gpu",
                    "32768",
                    "--num-hidden-layers",
                    str(target_l),
                    "--dry-run",
                ]
            )
            plan = bench.build_benchmark_plan(args)
            assert plan["status"] == "dry_run_ok"
            assert plan["config"]["num_hidden_layers"] == target_l
            assert plan["flops"]["num_hidden_layers"] == target_l

            if profile == "gemma4":
                assert len(tc["layer_types"]) == target_l
                assert tc["layer_types"][-1] == "full_attention"
                assert "sliding_attention" in tc["layer_types"]
                plc = tc["per_layer_config"]
                expected_full_keys = {
                    f"{i:02d}"
                    for i, lt in enumerate(tc["layer_types"])
                    if lt == "full_attention"
                }
                assert set(plc.keys()) == expected_full_keys
                for k in expected_full_keys:
                    assert plc[k]["head_dim"] == 512
                    assert plc[k]["num_key_value_heads"] == 2
                if target_l == 4:
                    assert tc["layer_types"] == [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ]
                    assert plc["03"]["num_key_value_heads"] == 2
            elif profile in ("qwen35", "qwen38", "qwen4_35b"):
                assert len(tc["layer_types"]) == target_l
                assert "linear_attention" in tc["layer_types"]
                assert "full_attention" in tc["layer_types"]
                if profile in ("qwen38", "qwen4_35b"):
                    assert tc["ple_layer_ids"] == [2]
            elif profile == "glm5":
                assert tc["first_k_dense_replace"] == min(1, target_l // 4) == 1
                assert tc["mlp_layer_types"] == ["dense"] + ["sparse"] * (target_l - 1)
                assert len(tc["indexer_types"]) == target_l
                assert tc["indexer_types"][0] == "full"
                assert "shared" in tc["indexer_types"]
                assert len(tc["layer_types"]) == target_l
            elif profile == "inkling2":
                assert len(tc["layer_types"]) == target_l
                assert tc["layer_types"][-1] == "hybrid"
                assert tc["local_layer_ids"] == list(range(target_l - 1))
            elif profile == "deepseek_v41":
                assert len(tc["compress_ratios"]) == target_l
                if target_l == 4:
                    assert tc["compress_ratios"] == [0, 2, 1, 1]
                    assert tc["kv_source_layer_ids"] == [1, 2]
                    assert tc["index_source_layer_ids"] == [1, 2, 3]
                    assert tc["candidate_source_layer_id"] == 2
                else:
                    assert target_l == 6
                    assert tc["compress_ratios"] == [0, 2, 2, 1, 1, 1]
                    assert tc["kv_source_layer_ids"] == [1, 3]
                    assert tc["index_source_layer_ids"] == [1, 3, 4]
                    assert tc["candidate_source_layer_id"] == 3
                assert tc["engram_layer_ids"] == [1]
                assert tc["engram_num_embeddings"] == [12928000]

    # GLM-5 at L=2 sets first_k_dense_replace=0 (0 dense + 2 sparse) so 100% MoE.
    glm5_2l = bench.truncate_model_config_for_shallow_layers(
        full_cfgs["glm5"], 2, model_profile="glm5"
    )
    assert glm5_2l["first_k_dense_replace"] == 0
    assert glm5_2l["mlp_layer_types"] == ["sparse", "sparse"]

    # Qwen3.8 at L=2 drops out-of-range ple_layer_ids=[2, ...].
    q38_2l = bench.truncate_model_config_for_shallow_layers(
        full_cfgs["qwen38"], 2, model_profile="qwen38"
    )
    assert q38_2l["text_config"]["ple_layer_ids"] == []
    assert q38_2l["text_config"]["layer_types"] == ["linear_attention", "full_attention"]

    # Negative validation: invalid --num-hidden-layers <= 0 or > orig_layers fail closed.
    bad_args = parser.parse_args(
        ["--model", str(tmp_path / "ckpt_glm5"), "--model-profile", "glm5", "--num-hidden-layers", "0"]
    )
    with pytest.raises(ValueError, match="--num-hidden-layers"):
        bench.validate_args(bad_args)
    with pytest.raises(ValueError, match="exceeds config num_hidden_layers"):
        bench.truncate_model_config_for_shallow_layers(full_cfgs["gemma4"], 40, model_profile="gemma4")

    # Verify _launch_torchrun_slice forwards --num-hidden-layers to child worker command.
    launched_cmds: list[list[str]] = []

    def _fake_subprocess_run(cmd, **_kwargs):
        launched_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(bench.subprocess, "run", _fake_subprocess_run)
    args_4l = parser.parse_args(
        [
            "--model",
            str(tmp_path / "ckpt_glm5"),
            "--model-profile",
            "glm5",
            "--arm",
            "invariant_veomni",
            "--gpus",
            "0,1",
            "--ep-sizes",
            "1",
            "--num-hidden-layers",
            "4",
            "--dry-run",
        ]
    )
    cfg_4l = bench.validate_args(args_4l)
    bench._launch_torchrun_slice(args_4l, cfg_4l, arm="invariant_veomni", ep_size=1)
    assert len(launched_cmds) == 1
    cmd = launched_cmds[0]
    assert "--num-hidden-layers" in cmd
    assert cmd[cmd.index("--num-hidden-layers") + 1] == "4"

    # Verify real HF config class rebuild via _truncate_hf_config_for_shallow_layers AND
    # full-width 4L Gemma 4 _build_gemma4_invariant_meta_module(..., prepare_training=True)
    # succeeds cleanly without "num_hidden_layers=4, expected 30"!
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gemma4 import modeling_gemma4
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41Config,
    )
    from invariant_kernel.integrations.transformers.gemma4 import (
        direct_rope,
        invariant_attention,
        modeling as gemma4_modeling,
    )

    for prof, hf_cfg in (
        ("inkling2", Inkling2Config()),
        ("glm5", GlmMoeDsaConfig()),
        ("qwen35", Qwen3_5MoeConfig()),
        ("deepseek_v41", DeepseekV41Config()),
    ):
        rebuilt = bench._truncate_hf_config_for_shallow_layers(hf_cfg, 4, model_profile=prof)
        rtc = rebuilt.get_text_config() if hasattr(rebuilt, "get_text_config") else rebuilt
        assert int(rtc.num_hidden_layers) == 4, prof

    # Full-width 30L Gemma 4 -> truncated to 4L -> _build_gemma4_invariant_meta_module(prepare_training=True)
    gemma4_full_cfg = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=262144,
            hidden_size=2816,
            intermediate_size=2112,
            num_hidden_layers=30,
            layer_types=[
                "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
                for i in range(30)
            ],
            num_attention_heads=16,
            num_key_value_heads=8,
            num_global_key_value_heads=2,
            head_dim=256,
            global_head_dim=512,
            attention_k_eq_v=True,
            attention_bias=False,
            sliding_window=1024,
            enable_moe_block=True,
            num_experts=128,
            top_k_experts=8,
            moe_intermediate_size=704,
            hidden_size_per_layer_input=0,
            num_kv_shared_layers=0,
            use_cache=False,
        ),
        vision_config=Gemma4VisionConfig(
            hidden_size=1152,
            intermediate_size=4304,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=16,
            head_dim=72,
        ),
    )
    gemma4_4l_cfg = bench._truncate_hf_config_for_shallow_layers(
        gemma4_full_cfg, 4, model_profile="gemma4"
    )
    assert gemma4_4l_cfg.text_config.num_hidden_layers == 4
    assert gemma4_4l_cfg.text_config.layer_types == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert gemma4_4l_cfg.text_config.per_layer_config[3].head_dim == 512
    assert gemma4_4l_cfg.text_config.per_layer_config[3].num_key_value_heads == 2
    assert gemma4_4l_cfg.text_config.per_layer_config[3].attention_k_eq_v is True
    assert gemma4_4l_cfg.text_config.per_layer_config[0].head_dim == 256
    assert gemma4_4l_cfg.text_config.per_layer_config[0].num_key_value_heads == 8

    # Preserve process-wide Gemma 4 hooks across tests.
    monkeypatch.setattr(
        modeling_gemma4, "apply_rotary_pos_emb", modeling_gemma4.apply_rotary_pos_emb
    )
    monkeypatch.setattr(
        direct_rope, "_DIRECT_ROPE_SELECTED", direct_rope._DIRECT_ROPE_SELECTED
    )
    monkeypatch.setattr(
        invariant_attention,
        "_load_shared_attention_api",
        invariant_attention._load_shared_attention_api,
    )
    monkeypatch.setattr(
        invariant_attention._InvariantFrontierAttention,
        "backward",
        invariant_attention._InvariantFrontierAttention.backward,
    )
    monkeypatch.setattr(
        gemma4_modeling.Gemma4ModelWithDummyMediaZeroDependency,
        "forward",
        gemma4_modeling.Gemma4ModelWithDummyMediaZeroDependency.forward,
    )
    monkeypatch.setattr(
        modeling_gemma4.Gemma4TextModel,
        "forward",
        modeling_gemma4.Gemma4TextModel.forward,
    )
    had_triton_gqa = "triton_gqa" in ALL_ATTENTION_FUNCTIONS
    prev_triton_gqa = ALL_ATTENTION_FUNCTIONS.get("triton_gqa")
    try:
        gemma4_4l_mod = bench._build_gemma4_invariant_meta_module(
            gemma4_4l_cfg, prepare_training=True
        )
        assert gemma4_4l_mod.config.text_config.num_hidden_layers == 4
        assert len(gemma4_4l_mod.model.language_model.layers) == 4
        assert all(p.is_meta for _, p in gemma4_4l_mod.named_parameters())
        assert all(not b.is_meta for _, b in gemma4_4l_mod.named_buffers())
        assert hasattr(gemma4_4l_mod, "_gemma4_invariant_router_patch_stats")
        assert hasattr(gemma4_4l_mod, "_gemma4_chunked_output_installed")
    finally:
        if had_triton_gqa:
            ALL_ATTENTION_FUNCTIONS["triton_gqa"] = prev_triton_gqa
        else:
            ALL_ATTENTION_FUNCTIONS.pop("triton_gqa", None)


# ---------------------------------------------------------------------------
# 5. #431 P0-C2: Fake 2-Rank Process Group / SP Chunked CE Parity (GLM-5.3, Inkling-2, DeepSeek-V4.1)
# ---------------------------------------------------------------------------


class _SimulatedTwoRankGroup:
    """Two-thread CPU barrier process group that detects collective deadlocks and sums tensors."""

    def __init__(self, world_size: int = 2, timeout_s: float = 5.0) -> None:
        import threading

        self.world_size = int(world_size)
        self._barrier = threading.Barrier(self.world_size, timeout=timeout_s)
        self._lock = threading.Lock()
        self._slots: list[torch.Tensor] = []
        self.all_reduce_calls = 0

    def all_reduce(self, tensor: torch.Tensor, op: Any = None, group: Any = None) -> None:
        del op, group
        with self._lock:
            self._slots.append(tensor)
            self.all_reduce_calls += 1
        idx = self._barrier.wait()
        if idx == 0:
            total = self._slots[0].clone()
            for other in self._slots[1:]:
                total = total + other
            for slot in self._slots:
                slot.copy_(total)
            self._slots.clear()
        self._barrier.wait()


def _run_two_rank_ce(
    monkeypatch: pytest.MonkeyPatch,
    fn_rank0,
    fn_rank1,
    *,
    sp_enabled: bool = False,
) -> tuple[Any, Any, _SimulatedTwoRankGroup]:
    """Execute ``fn_rank0`` and ``fn_rank1`` concurrently against a 2-rank simulated PG."""
    from concurrent.futures import ThreadPoolExecutor

    sim_pg = _SimulatedTwoRankGroup(world_size=2)
    with monkeypatch.context() as mp:
        mp.setattr(torch.distributed, "is_available", lambda: True)
        mp.setattr(torch.distributed, "is_initialized", lambda: True)
        mp.setattr(
            torch.distributed,
            "all_reduce",
            lambda tensor, op=None, group=None, async_op=False: sim_pg.all_reduce(
                tensor, op=op, group=group
            ),
        )
        mp.setattr(
            torch.distributed,
            "get_world_size",
            lambda group=None: sim_pg.world_size,
        )

        from veomni.distributed import parallel_state

        if sp_enabled:
            mp.setattr(
                parallel_state,
                "_PARALLEL_STATE",
                SimpleNamespace(sp_enabled=True, sp_group=sim_pg),
            )
        else:
            mp.setattr(parallel_state, "_PARALLEL_STATE", None)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(fn_rank0, sim_pg)
            f1 = pool.submit(fn_rank1, sim_pg)
            r0 = f0.result(timeout=10.0)
            r1 = f1.result(timeout=10.0)
    return r0, r1, sim_pg


@pytest.mark.contract
def test_veomni_chunked_ce_loss_reduction_group_and_sp_exact_loss_and_grad_scale_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P0-C2 across GLM-5.3, Inkling-2, DeepSeek-V4.1, and fallback ReduceLoss on CPU.

    Covers:
    1. Asymmetric ``n_valid == 0`` on rank 0 vs ``n_valid > 0`` on rank 1 (no deadlock,
       identical global mean forward loss, exact zero grad on rank 0, exact ``* world_size``
       gradient scale on rank 1 so DP/FSDP2 average matches combined single-rank CE).
    2. Unequal non-zero valid token counts across 2 ranks (forward loss parity & exact
       DP/FSDP2-averaged parameter gradient parity).
    3. Both ranks all-ignored (returns exact 0.0 without NaN).
    4. ``sp_enabled=True`` with ``shift_labels=None`` and ``loss_reduction_group=None``
       (no double causal shift; 1:1 alignment including index 0 and last token; still
       reduces via ``reduce_sequence_parallel_loss`` over ``sp_group``).
    5. ``shift_labels`` precedence over ``labels`` under ``sp_enabled=True``, shape mismatch
       ``ValueError``, and ``_FallbackReduceLoss`` parity when ``veomni`` is absent.
    """
    pytest.importorskip("veomni")

    from invariant_kernel.integrations.veomni._common import (
        _FallbackReduceLoss,
        compute_veomni_chunked_ce_loss,
    )
    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        _chunked_ce_loss as dsv41_chunked_ce_loss,
    )
    from invariant_kernel.integrations.veomni.glm5 import _glm5_chunked_ce_loss
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        _chunked_softcapped_ce_loss as inkling2_chunked_ce_loss,
    )

    hidden_dim = 16
    vocab_size = 37
    softcap = 30.0
    torch.manual_seed(123)
    base_weight = torch.randn((vocab_size, hidden_dim), dtype=torch.float32) * 0.2

    def _ref_ce_and_grads(
        h_list: list[torch.Tensor],
        lbl_list: list[torch.Tensor],
        *,
        is_softcap: bool,
        already_shifted: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        w_ref = base_weight.clone().detach().requires_grad_(True)
        h_refs = [h.detach().clone().requires_grad_(True) for h in h_list]
        logits_parts = []
        target_parts = []
        for h_r, lbl_r in zip(h_refs, lbl_list):
            if already_shifted:
                logits_r = F.linear(h_r, w_ref).float()
                tgt_r = lbl_r
            else:
                logits_r = F.linear(h_r[:, :-1, :], w_ref).float()
                tgt_r = lbl_r[:, 1:]
            if is_softcap:
                logits_r = torch.tanh(logits_r / softcap) * softcap
            logits_parts.append(logits_r.reshape(-1, vocab_size))
            target_parts.append(tgt_r.reshape(-1))
        all_logits = torch.cat(logits_parts, dim=0)
        all_targets = torch.cat(target_parts, dim=0)
        loss_ref = F.cross_entropy(all_logits, all_targets, ignore_index=-100, reduction="mean")
        loss_ref.backward()
        assert w_ref.grad is not None
        return loss_ref.detach(), [h.grad.detach() for h in h_refs], w_ref.grad.detach()

    def _call_model_ce(
        model_name: str,
        h: torch.Tensor,
        head: nn.Linear,
        *,
        labels: torch.Tensor | None = None,
        shift_labels: torch.Tensor | None = None,
        loss_reduction_group: Any = None,
    ) -> torch.Tensor:
        if model_name == "glm5":
            return _glm5_chunked_ce_loss(
                h,
                head,
                labels=labels,
                shift_labels=shift_labels,
                loss_reduction_group=loss_reduction_group,
                chunk_size=3,
            )
        if model_name == "inkling2":
            return inkling2_chunked_ce_loss(
                h,
                head,
                softcap,
                labels=labels,
                shift_labels=shift_labels,
                loss_reduction_group=loss_reduction_group,
                chunk_size=3,
            )
        if model_name == "deepseek_v41":
            return dsv41_chunked_ce_loss(
                h,
                head,
                labels=labels,
                shift_labels=shift_labels,
                loss_reduction_group=loss_reduction_group,
                chunk_size=3,
            )
        raise AssertionError(model_name)

    def _make_head() -> nn.Linear:
        head = nn.Linear(hidden_dim, vocab_size, bias=False, dtype=torch.float32)
        with torch.no_grad():
            head.weight.copy_(base_weight)
        return head

    for model_name, is_softcap in (
        ("glm5", False),
        ("inkling2", True),
        ("deepseek_v41", False),
    ):
        # 1. Asymmetric rank 0 (n_valid == 0) vs rank 1 (n_valid == 5) with explicit group
        torch.manual_seed(201)
        h0_src = torch.randn((1, 8, hidden_dim), dtype=torch.float32)
        h1_src = torch.randn((1, 8, hidden_dim), dtype=torch.float32)
        lbl0 = torch.full((1, 8), -100, dtype=torch.long)
        lbl1 = torch.tensor([[3, 5, -100, 11, 17, -100, 23, 29]], dtype=torch.long)
        ref_loss, ref_h_grads, ref_w_grad = _ref_ce_and_grads(
            [h0_src, h1_src], [lbl0, lbl1], is_softcap=is_softcap, already_shifted=False
        )

        def _worker_asym(h_src: torch.Tensor, lbl: torch.Tensor):
            def _run(pg):
                h = h_src.detach().clone().requires_grad_(True)
                head = _make_head()
                loss = _call_model_ce(
                    model_name, h, head, labels=lbl, loss_reduction_group=pg
                )
                loss.backward()
                assert head.weight.grad is not None, (
                    f"{model_name}: lm_head.weight.grad must be populated (zero tensor, never None) "
                    "even on n_valid==0 ranks for FSDP2 reduce_scatter symmetry"
                )
                w_grad = head.weight.grad.detach().clone()
                assert h.grad is not None and torch.isfinite(h.grad).all()
                return loss.detach(), h.grad.detach(), w_grad

            return _run

        (l0, hg0, wg0), (l1, hg1, wg1), pg_asym = _run_two_rank_ce(
            monkeypatch,
            _worker_asym(h0_src, lbl0),
            _worker_asym(h1_src, lbl1),
            sp_enabled=False,
        )
        assert pg_asym.all_reduce_calls == 4, f"{model_name}: both ranks must run 2 all_reduces each"
        assert torch.allclose(l0, ref_loss, atol=1e-6, rtol=1e-6), model_name
        assert torch.allclose(l1, ref_loss, atol=1e-6, rtol=1e-6), model_name
        assert torch.equal(hg0, torch.zeros_like(hg0)), model_name
        assert torch.equal(wg0, torch.zeros_like(wg0)), model_name
        assert torch.allclose(hg1 / 2.0, ref_h_grads[1], atol=1e-5, rtol=1e-5), model_name
        assert torch.allclose((wg0 + wg1) / 2.0, ref_w_grad, atol=1e-5, rtol=1e-5), model_name

        # 2. Unequal non-zero valid counts across rank 0 (n_valid=2) and rank 1 (n_valid=5)
        lbl0_ne = torch.tensor([[1, 4, -100, -100, 9, -100, -100, -100]], dtype=torch.long)
        ref_loss_ne, ref_h_ne, ref_w_ne = _ref_ce_and_grads(
            [h0_src, h1_src], [lbl0_ne, lbl1], is_softcap=is_softcap, already_shifted=False
        )
        (l0_ne, hg0_ne, wg0_ne), (l1_ne, hg1_ne, wg1_ne), _ = _run_two_rank_ce(
            monkeypatch,
            _worker_asym(h0_src, lbl0_ne),
            _worker_asym(h1_src, lbl1),
            sp_enabled=False,
        )
        assert torch.allclose(l0_ne, ref_loss_ne, atol=1e-6, rtol=1e-6), model_name
        assert torch.allclose(l1_ne, ref_loss_ne, atol=1e-6, rtol=1e-6), model_name
        assert torch.allclose(hg0_ne / 2.0, ref_h_ne[0], atol=1e-5, rtol=1e-5), model_name
        assert torch.allclose(hg1_ne / 2.0, ref_h_ne[1], atol=1e-5, rtol=1e-5), model_name
        assert torch.allclose((wg0_ne + wg1_ne) / 2.0, ref_w_ne, atol=1e-5, rtol=1e-5), model_name

        # 3. Both ranks all-ignored -> exact 0.0, finite zero gradients (no 0/0 NaN)
        (l0_z, hg0_z, wg0_z), (l1_z, hg1_z, wg1_z), _ = _run_two_rank_ce(
            monkeypatch,
            _worker_asym(h0_src, lbl0),
            _worker_asym(h1_src, lbl0),
            sp_enabled=False,
        )
        assert float(l0_z) == 0.0 and float(l1_z) == 0.0
        assert torch.equal(hg0_z, torch.zeros_like(hg0_z))
        assert torch.equal(hg1_z, torch.zeros_like(hg1_z))
        assert torch.equal(wg0_z, torch.zeros_like(wg0_z))
        assert torch.equal(wg1_z, torch.zeros_like(wg1_z))

        # 4. sp_enabled=True with labels (collator-shifted 1:1) & loss_reduction_group=None
        # Include valid tokens at index 0 and last index 7 so any double shift is immediately caught.
        sp_lbl0 = torch.tensor([[2, -100, 7, -100, -100, 14, -100, 31]], dtype=torch.long)
        sp_lbl1 = torch.tensor([[6, 8, -100, 13, 19, -100, 27, 35]], dtype=torch.long)
        ref_loss_sp, ref_h_sp, ref_w_sp = _ref_ce_and_grads(
            [h0_src, h1_src], [sp_lbl0, sp_lbl1], is_softcap=is_softcap, already_shifted=True
        )

        def _worker_sp(h_src: torch.Tensor, lbl: torch.Tensor):
            def _run(_pg):
                h = h_src.detach().clone().requires_grad_(True)
                head = _make_head()
                # Pass loss_reduction_group=None intentionally: SP must still reduce over sp_group.
                loss = _call_model_ce(
                    model_name, h, head, labels=lbl, loss_reduction_group=None
                )
                loss.backward()
                assert h.grad is not None and head.weight.grad is not None
                return loss.detach(), h.grad.detach(), head.weight.grad.detach()

            return _run

        (l0_sp, hg0_sp, wg0_sp), (l1_sp, hg1_sp, wg1_sp), pg_sp = _run_two_rank_ce(
            monkeypatch,
            _worker_sp(h0_src, sp_lbl0),
            _worker_sp(h1_src, sp_lbl1),
            sp_enabled=True,
        )
        assert pg_sp.all_reduce_calls == 4, f"{model_name}: sp_enabled must trigger SP reduction"
        assert torch.allclose(l0_sp, ref_loss_sp, atol=1e-6, rtol=1e-6), model_name
        assert torch.allclose(l1_sp, ref_loss_sp, atol=1e-6, rtol=1e-6), model_name
        assert torch.allclose(hg0_sp / 2.0, ref_h_sp[0], atol=1e-5, rtol=1e-5), model_name
        assert torch.allclose(hg1_sp / 2.0, ref_h_sp[1], atol=1e-5, rtol=1e-5), model_name
        assert torch.allclose((wg0_sp + wg1_sp) / 2.0, ref_w_sp, atol=1e-5, rtol=1e-5), model_name

        # Confirm single-rank non-SP shifted loss would differ from SP 1:1 loss (non-trivial oracle).
        non_sp_ref_loss, _, _ = _ref_ce_and_grads(
            [h0_src, h1_src], [sp_lbl0, sp_lbl1], is_softcap=is_softcap, already_shifted=False
        )
        assert not torch.allclose(ref_loss_sp, non_sp_ref_loss, atol=1e-3)

    # 5. shift_labels precedence under sp_enabled=True & shape mismatch ValueError
    head_check = _make_head()
    h_check = torch.randn((1, 6, hidden_dim), dtype=torch.float32)
    lbl_ignored = torch.full((1, 6), -100, dtype=torch.long)
    shift_override = torch.tensor([[1, 2, -100, 4, 5, 6]], dtype=torch.long)
    loss_override = compute_veomni_chunked_ce_loss(
        h_check,
        lambda fh, idx, y: F.log_softmax(head_check(fh.index_select(0, idx)).float(), dim=-1)
        .gather(-1, y.unsqueeze(-1))
        .squeeze(-1),
        labels=lbl_ignored,
        shift_labels=shift_override,
        sp_enabled=True,
    )
    expected_override = F.cross_entropy(
        head_check(h_check.reshape(-1, hidden_dim)).float(),
        shift_override.reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(loss_override, expected_override, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="token count mismatch"):
        compute_veomni_chunked_ce_loss(
            h_check,
            lambda fh, idx, y: fh.new_zeros((idx.numel(),)),
            shift_labels=torch.zeros((1, 4), dtype=torch.long),
            sp_enabled=False,
        )

    # 6. Direct verification of _FallbackReduceLoss (no-veomni fallback)
    def _fallback_worker(val: float, n_tok: int):
        def _run(pg):
            x = torch.tensor(val, dtype=torch.float32, requires_grad=True)
            out = _FallbackReduceLoss.apply(x, torch.tensor(n_tok, dtype=torch.long), pg)
            out.backward()
            assert x.grad is not None
            return out.detach(), x.grad.detach()

        return _run

    (fl0, fg0), (fl1, fg1), _ = _run_two_rank_ce(
        monkeypatch,
        _fallback_worker(1.5, 2),
        _fallback_worker(3.0, 6),
        sp_enabled=False,
    )
    expected_global = (1.5 * 2 + 3.0 * 6) / 8.0
    assert abs(float(fl0) - expected_global) < 1e-6
    assert abs(float(fl1) - expected_global) < 1e-6
    # grad_x = world_size * local_n / global_n
    assert abs(float(fg0) - (2.0 * 2.0 / 8.0)) < 1e-6
    assert abs(float(fg1) - (2.0 * 6.0 / 8.0)) < 1e-6


# ---------------------------------------------------------------------------
# 6. #431 P1-C1: GLM-5.3 SM100 score_hidden_rows Routing & logits_to_keep Parity
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_glm5_veomni_head_fallback_sm100_routing_and_logits_to_keep_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GLM-5.3 fallback hook routes SM100 CUDA to ``score_hidden_rows`` and ignores ``logits_to_keep`` on labels."""
    pytest.importorskip("veomni")
    pytest.importorskip("transformers")

    from transformers import GlmMoeDsaConfig
    from veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaForCausalLM,
    )

    from invariant_kernel.integrations.transformers import (
        _chunked_output_base as chunked_base_mod,
    )
    from invariant_kernel.integrations.transformers.glm5 import (
        chunked_output as glm5_chunked_mod,
    )
    from invariant_kernel.integrations.veomni.glm5 import (
        _install_glm5_veomni_causal_lm_labels_hook,
        build_glm5_veomni_eager_ops_config,
        install_glm5_veomni_forward,
        patch_veomni_glm_moe_dsa_mask_abi,
        preserve_glm5_fp32_params,
    )
    from invariant_kernel.kernels.common import arch as arch_mod

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    # 6a. SM100 routing via _glm5_veomni_head_fallback_forward (no _glm5_dense_head_forward,
    #     matching install_output_hooks=False) AND via FSDP2 pre-unshard sharded -> unsharded swap.
    score_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _spy_score_hidden_rows(hidden: torch.Tensor, weight: torch.Tensor, request: Any, **_kw):
        score_calls.append((tuple(hidden.shape), tuple(weight.shape)))
        return {
            "log_probs": torch.zeros(
                (int(request.labels.numel()),), dtype=torch.float32, requires_grad=hidden.requires_grad
            )
            + hidden.sum().to(torch.float32) * 0.0
        }

    def _forbid_checkpoint_fallback(*_args, **_kwargs):
        raise AssertionError(
            "GLM-5.3 SM100 labels CE must route to score_hidden_rows (run_fused_selected_head), "
            "not checkpointed score_chunked_lm_head_rows fallback"
        )

    monkeypatch.setattr(arch_mod, "is_sm100", lambda _dev=None: True)
    monkeypatch.setattr(glm5_chunked_mod, "score_hidden_rows", _spy_score_hidden_rows)
    monkeypatch.setattr(
        chunked_base_mod, "score_chunked_lm_head_rows", _forbid_checkpoint_fallback
    )

    h_sm100 = (
        torch.randn((1, 5, 6_144), dtype=torch.bfloat16)
        .as_subclass(_FakeCudaTensor)
        .requires_grad_(True)
    )
    # Zero-copy 12 KB expanded view with exact full GLM-5.3 LM-head shape (154880, 6144).
    w_unsharded_sm100 = (
        torch.zeros((1, 6_144), dtype=torch.bfloat16)
        .expand(154_880, 6_144)
        .as_subclass(_FakeCudaTensor)
    )
    w_sharded_pre = (
        torch.zeros((1, 6_144), dtype=torch.bfloat16)
        .expand(19_360, 6_144)
        .as_subclass(_FakeCudaTensor)
    )

    class _StubGlm5Backbone(nn.Module):
        def __init__(self, out_h: torch.Tensor) -> None:
            super().__init__()
            self.out_h = out_h

        def forward(self, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                last_hidden_state=self.out_h,
                past_key_values=None,
                hidden_states=None,
                attentions=None,
            )

    class _StubGlm5CausalLM(nn.Module):
        def __init__(self, out_h: torch.Tensor, init_weight: torch.Tensor) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=154_880)
            self.model = _StubGlm5Backbone(out_h)
            self.lm_head = nn.Module()
            self.lm_head.weight = init_weight
            self.lm_head.bias = None
            self.lm_head.forward = lambda x: x  # type: ignore[assignment]

        def forward(self, **_kwargs: Any) -> SimpleNamespace:
            raise AssertionError("labels=None path should not run")

    lbl_sm100 = torch.tensor([[10, 20, 30, -100, 40]], dtype=torch.long)

    # Case 1: Only _install_glm5_veomni_causal_lm_labels_hook (no _glm5_dense_head_forward).
    stub_fallback_only = _StubGlm5CausalLM(h_sm100, w_unsharded_sm100)
    _install_glm5_veomni_causal_lm_labels_hook(stub_fallback_only)
    assert not hasattr(stub_fallback_only.lm_head, "_glm5_dense_head_forward")
    out_fb = stub_fallback_only(input_ids=lbl_sm100, labels=lbl_sm100, logits_to_keep=1)
    assert out_fb.logits is None and out_fb.loss is not None
    assert len(score_calls) == 1
    assert score_calls[-1] == ((5, 6_144), (154_880, 6_144))

    # Case 2: Both hooks installed, but FSDP2 pre-unshard weight has sharded shape (19360, 6144)
    #         and FSDP2 pre-forward hook unshards it to (154880, 6144) upon crossing lm_head.
    stub_fsdp = _StubGlm5CausalLM(h_sm100, w_sharded_pre)
    _install_glm5_veomni_causal_lm_labels_hook(stub_fsdp)
    glm5_chunked_mod.install_chunked_output(stub_fsdp)
    unshard_events: list[str] = []

    def _fake_fsdp_unshard(mod: nn.Module, _inp: Any) -> None:
        unshard_events.append("unshard")
        mod.weight = w_unsharded_sm100

    def _fake_fsdp_reshard(mod: nn.Module, _inp: Any, _out: Any) -> None:
        unshard_events.append("reshard")
        mod.weight = w_sharded_pre

    h_pre = stub_fsdp.lm_head.register_forward_pre_hook(_fake_fsdp_unshard)
    h_post = stub_fsdp.lm_head.register_forward_hook(_fake_fsdp_reshard)
    try:
        out_fsdp = stub_fsdp(input_ids=lbl_sm100, labels=lbl_sm100)
    finally:
        h_pre.remove()
        h_post.remove()
    assert out_fsdp.logits is None and out_fsdp.loss is not None
    assert unshard_events == ["unshard", "reshard"]
    assert len(score_calls) == 2
    assert score_calls[-1] == ((5, 6_144), (154_880, 6_144))

    # Undo spy monkeypatches before running real tiny GlmMoeDsaForCausalLM parity check.
    monkeypatch.undo()

    # 6b. Real tiny GlmMoeDsaForCausalLM after install_glm5_veomni_forward:
    #     logits_to_keep=1 with labels / shift_labels must not crash and must match logits_to_keep=0.
    patch_veomni_glm_moe_dsa_mask_abi()
    cfg = GlmMoeDsaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse"],
        indexer_types=["full", "shared"],
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"},
        tie_word_embeddings=False,
        use_cache=False,
    )
    cfg.ops_implementation = build_glm5_veomni_eager_ops_config()
    cfg._attn_implementation = "sdpa"

    torch.manual_seed(77)
    model = GlmMoeDsaForCausalLM(cfg)
    preserve_glm5_fp32_params(model)
    model = model.to(dtype=torch.float32)
    install_glm5_veomni_forward(model, fp8_w8a8=False, strict=False)
    model.train()

    ids = torch.tensor([[1, 5, 9, 12, 3, 7, 15, 22]], dtype=torch.long)
    mask = torch.ones_like(ids)
    labels = ids.clone()
    labels[0, 3] = -100
    shift_labels = F.pad(labels[:, 1:], (0, 1), value=-100)

    out_k0 = model(input_ids=ids, attention_mask=mask, labels=labels, logits_to_keep=0)
    out_k0.loss.backward()
    grad_k0 = model.lm_head.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    out_k1 = model(input_ids=ids, attention_mask=mask, labels=labels, logits_to_keep=1)
    assert out_k1.logits is None
    assert torch.allclose(out_k1.loss, out_k0.loss, atol=1e-6, rtol=1e-6)
    out_k1.loss.backward()
    assert torch.allclose(model.lm_head.weight.grad, grad_k0, atol=1e-6, rtol=1e-6)

    model.zero_grad(set_to_none=True)
    out_shift_k1 = model(
        input_ids=ids, attention_mask=mask, shift_labels=shift_labels, logits_to_keep=1
    )
    assert out_shift_k1.logits is None
    assert torch.allclose(out_shift_k1.loss, out_k0.loss, atol=1e-6, rtol=1e-6)

    # Generation branch (labels=None) still honors logits_to_keep=1.
    with torch.no_grad():
        out_gen = model(input_ids=ids, attention_mask=mask, logits_to_keep=1)
    assert out_gen.loss is None and out_gen.logits is not None
    assert tuple(out_gen.logits.shape) == (1, 1, 64)


# ---------------------------------------------------------------------------
# 7. #431 P0-C3 API: prepare_gemma4_model_for_training(..., strict_census=False) Shallow 4L
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_prepare_gemma4_model_for_training_strict_census_false_shallow_4l_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``prepare_gemma4_model_for_training(..., strict_census=False)`` prepares 4L Gemma 4 cleanly without config spoofing."""
    import inspect

    pytest.importorskip("transformers")
    pytest.importorskip("veomni")

    from transformers.initialization import no_init_weights
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gemma4 import modeling_gemma4
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )
    from veomni.models.checkpoint.weights import init_empty_weights

    from invariant_kernel.integrations.transformers.gemma4 import (
        direct_rope,
        invariant_attention,
        modeling as gemma4_modeling,
    )
    from invariant_kernel.integrations.transformers.gemma4.attention import (
        apply_gemma4_attention_backend,
        prepare_gemma4_attention_backend,
    )
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        Gemma4ForConditionalGenerationWithSparseSFTLoss,
        prepare_gemma4_model_for_training,
    )

    sig = inspect.signature(prepare_gemma4_model_for_training)
    assert "strict_census" in sig.parameters
    assert sig.parameters["strict_census"].default is True

    gemma4_4l_cfg = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=262144,
            hidden_size=2816,
            intermediate_size=2112,
            num_hidden_layers=4,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            num_attention_heads=16,
            num_key_value_heads=8,
            num_global_key_value_heads=2,
            head_dim=256,
            global_head_dim=512,
            attention_k_eq_v=True,
            attention_bias=False,
            sliding_window=1024,
            enable_moe_block=True,
            num_experts=128,
            top_k_experts=8,
            moe_intermediate_size=704,
            hidden_size_per_layer_input=0,
            num_kv_shared_layers=0,
            use_cache=False,
        ),
        vision_config=Gemma4VisionConfig(
            hidden_size=1152,
            intermediate_size=4304,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=16,
            head_dim=72,
        ),
    )
    gemma4_4l_cfg._attn_implementation = "sdpa"
    gemma4_4l_cfg.text_config._attn_implementation = "sdpa"

    # Preserve process-wide Gemma 4 hooks across tests.
    monkeypatch.setattr(
        modeling_gemma4, "apply_rotary_pos_emb", modeling_gemma4.apply_rotary_pos_emb
    )
    monkeypatch.setattr(
        direct_rope, "_DIRECT_ROPE_SELECTED", direct_rope._DIRECT_ROPE_SELECTED
    )
    monkeypatch.setattr(
        invariant_attention,
        "_load_shared_attention_api",
        invariant_attention._load_shared_attention_api,
    )
    monkeypatch.setattr(
        invariant_attention._InvariantFrontierAttention,
        "backward",
        invariant_attention._InvariantFrontierAttention.backward,
    )
    monkeypatch.setattr(
        gemma4_modeling.Gemma4ModelWithDummyMediaZeroDependency,
        "forward",
        gemma4_modeling.Gemma4ModelWithDummyMediaZeroDependency.forward,
    )
    monkeypatch.setattr(
        modeling_gemma4.Gemma4TextModel,
        "forward",
        modeling_gemma4.Gemma4TextModel.forward,
    )
    had_triton_gqa = "triton_gqa" in ALL_ATTENTION_FUNCTIONS
    prev_triton_gqa = ALL_ATTENTION_FUNCTIONS.get("triton_gqa")
    try:
        prepare_gemma4_attention_backend("triton_gqa")
        with no_init_weights(), init_empty_weights():
            module = Gemma4ForConditionalGenerationWithSparseSFTLoss(gemma4_4l_cfg)
        module.to(dtype=torch.float32)
        module.set_dummy_vision(enabled=False)
        apply_gemma4_attention_backend(module, "triton_gqa")

        # Default strict_census=True still rejects shallow 4L configs.
        with pytest.raises(RuntimeError, match="num_hidden_layers=4, expected 30"):
            prepare_gemma4_model_for_training(module, enable_training_optimizations=True)

        # Non-bool strict_census fails fast with TypeError.
        with pytest.raises(TypeError, match="strict_census must be a bool"):
            prepare_gemma4_model_for_training(module, strict_census=0)  # type: ignore[arg-type]

        # strict_census=False prepares the 4L model directly without mutating text_config.
        prepared = prepare_gemma4_model_for_training(
            module,
            enable_training_optimizations=True,
            strict_census=False,
        )
        assert prepared is module
        assert module.config.text_config.num_hidden_layers == 4
        assert len(module.model.language_model.layers) == 4
        assert module._gemma4_invariant_router_patch_stats["target_routers"] == 4
        assert module._gemma4_invariant_experts_patch_stats["target_experts"] == 4
        assert module._gemma4_invariant_o_proj_patch_stats["target_output_projections"] == 4
        assert module._gemma4_invariant_split_qkv_patch_stats["target_q_projections"] == 4
        assert module._gemma4_invariant_split_qkv_patch_stats["target_k_projections"] == 4
        assert module._gemma4_invariant_split_qkv_patch_stats["target_v_projections"] == 3
        assert module._gemma4_controlled_dense_mlp_patch_stats["installed_dense_mlp_projections"] == 12
        assert module._gemma4_invariant_rope_patch_stats["target_text_rotaries"] == 1
        assert module._gemma4_training_optimization_stats["enabled"] is True

        # strict_census=False still rejects bad per-layer geometry (e.g., unsupported hidden_size).
        bad_cfg = Gemma4Config(
            text_config=Gemma4TextConfig(
                vocab_size=262144,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                num_attention_heads=16,
                num_key_value_heads=8,
                num_global_key_value_heads=2,
                head_dim=256,
                global_head_dim=512,
                attention_k_eq_v=True,
                attention_bias=False,
                sliding_window=1024,
                enable_moe_block=True,
                num_experts=128,
                top_k_experts=8,
                moe_intermediate_size=704,
                hidden_size_per_layer_input=0,
                num_kv_shared_layers=0,
                use_cache=False,
            ),
        )
        with no_init_weights(), init_empty_weights():
            bad_mod = Gemma4ForConditionalGenerationWithSparseSFTLoss(bad_cfg)
        with pytest.raises(RuntimeError, match="hidden_size=128, expected 2816"):
            prepare_gemma4_model_for_training(
                bad_mod, enable_training_optimizations=True, strict_census=False
            )

        # R2-P1-19: strict_census=False must NOT weaken explicit require_invariant_vision or
        # require_invariant_output_projection checks when required providers/towers are missing.
        from invariant_kernel.integrations.transformers.gemma4 import (
            invariant_linear as gemma4_inv_linear,
            invariant_vision as gemma4_inv_vision,
        )

        with no_init_weights(), init_empty_weights():
            mod_no_vis_provider = Gemma4ForConditionalGenerationWithSparseSFTLoss(gemma4_4l_cfg)
        mod_no_vis_provider.to(dtype=torch.float32)
        mod_no_vis_provider.set_dummy_vision(enabled=False)
        apply_gemma4_attention_backend(mod_no_vis_provider, "triton_gqa")
        monkeypatch.setattr(
            gemma4_inv_vision,
            "_load_vllm_vision_api",
            lambda: (_ for _ in ()).throw(ImportError("simulated missing vllm vision")),
        )
        with pytest.raises(RuntimeError, match="vLLM batch-invariant operator package"):
            prepare_gemma4_model_for_training(
                mod_no_vis_provider,
                require_invariant_vision=True,
                enable_training_optimizations=True,
                strict_census=False,
            )

        with no_init_weights(), init_empty_weights():
            mod_no_vis_tower = Gemma4ForConditionalGenerationWithSparseSFTLoss(gemma4_4l_cfg)
        mod_no_vis_tower.to(dtype=torch.float32)
        mod_no_vis_tower.set_dummy_vision(enabled=False)
        apply_gemma4_attention_backend(mod_no_vis_tower, "triton_gqa")
        monkeypatch.setattr(gemma4_inv_vision, "_gemma4_core", lambda _m: None)
        with pytest.raises(RuntimeError, match="found no vision tower"):
            prepare_gemma4_model_for_training(
                mod_no_vis_tower,
                require_invariant_vision=True,
                enable_training_optimizations=True,
                strict_census=False,
            )

        with no_init_weights(), init_empty_weights():
            mod_no_split_provider = Gemma4ForConditionalGenerationWithSparseSFTLoss(gemma4_4l_cfg)
        mod_no_split_provider.to(dtype=torch.float32)
        mod_no_split_provider.set_dummy_vision(enabled=False)
        apply_gemma4_attention_backend(mod_no_split_provider, "triton_gqa")
        monkeypatch.setattr(
            gemma4_inv_linear,
            "_load_shared_linear_api",
            lambda: (_ for _ in ()).throw(ImportError("simulated missing shared linear")),
        )
        with pytest.raises(RuntimeError, match="bundled shared linear provider"):
            prepare_gemma4_model_for_training(
                mod_no_split_provider,
                require_invariant_output_projection=True,
                enable_training_optimizations=True,
                strict_census=False,
            )
    finally:
        if had_triton_gqa:
            ALL_ATTENTION_FUNCTIONS["triton_gqa"] = prev_triton_gqa
        else:
            ALL_ATTENTION_FUNCTIONS.pop("triton_gqa", None)


@pytest.mark.contract
def test_r2_p0_7_fsdp2_symmetric_lm_head_collective_on_all_ignored_rank_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P0-7: n_valid==0 rank still crosses hooked FSDP2 lm_head once in fwd+bwd with exact 0 grad."""
    import threading
    from types import MethodType

    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        _chunked_ce_loss as dsv41_chunked_ce_loss,
        _install_veomni_deepseek_v41_head_scoring_hook,
    )
    from invariant_kernel.integrations.veomni.glm5 import (
        _glm5_chunked_ce_loss,
        _glm5_veomni_head_fallback_forward,
    )
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        _chunked_softcapped_ce_loss as inkling2_chunked_ce_loss,
        _install_veomni_inkling2_head_scoring_hook,
    )

    hidden_dim, vocab_size, softcap = 12, 32, 30.0
    torch.manual_seed(907)
    base_weight = torch.randn((vocab_size, hidden_dim), dtype=torch.float32) * 0.1
    h0_src = torch.randn((1, 6, hidden_dim), dtype=torch.float32)
    h1_src = torch.randn((1, 6, hidden_dim), dtype=torch.float32)
    lbl_empty = torch.full((1, 6), -100, dtype=torch.long)
    lbl_valid = torch.tensor([[2, 5, -100, 9, 13, 21]], dtype=torch.long)

    for model_name in ("glm5", "inkling2", "deepseek_v41"):
        fwd_barrier = threading.Barrier(2, timeout=5.0)
        bwd_barrier = threading.Barrier(2, timeout=5.0)
        call_counts = {0: {"fwd": 0, "bwd": 0}, 1: {"fwd": 0, "bwd": 0}}

        def _make_fsdp2_sim_head(rank: int) -> nn.Linear:
            head = nn.Linear(hidden_dim, vocab_size, bias=False, dtype=torch.float32)
            with torch.no_grad():
                head.weight.copy_(base_weight)
            holder = SimpleNamespace(lm_head=head)
            if model_name == "glm5":
                head._glm5_veomni_pre_fallback_head_forward = head.forward
                head.forward = MethodType(_glm5_veomni_head_fallback_forward, head)
            elif model_name == "inkling2":
                _install_veomni_inkling2_head_scoring_hook(holder)  # type: ignore[arg-type]
            else:
                _install_veomni_deepseek_v41_head_scoring_hook(holder)  # type: ignore[arg-type]

            def _pre_fwd(_mod, _inp):
                call_counts[rank]["fwd"] += 1
                fwd_barrier.wait()

            def _weight_grad_hook(grad: torch.Tensor):
                call_counts[rank]["bwd"] += 1
                bwd_barrier.wait()
                return grad

            head.register_forward_pre_hook(_pre_fwd)
            head.weight.register_hook(_weight_grad_hook)
            return head

        def _run_rank(rank: int, h_src: torch.Tensor, lbl: torch.Tensor):
            def _worker(pg):
                h = h_src.detach().clone().requires_grad_(True)
                head = _make_fsdp2_sim_head(rank)
                if model_name == "glm5":
                    loss = _glm5_chunked_ce_loss(
                        h, head, labels=lbl, loss_reduction_group=pg, chunk_size=3
                    )
                elif model_name == "inkling2":
                    loss = inkling2_chunked_ce_loss(
                        h, head, softcap, labels=lbl, loss_reduction_group=pg, chunk_size=3
                    )
                else:
                    loss = dsv41_chunked_ce_loss(
                        h, head, labels=lbl, loss_reduction_group=pg, chunk_size=3
                    )
                loss.backward()
                assert head.weight.grad is not None
                assert h.grad is not None
                return loss.detach(), h.grad.detach(), head.weight.grad.detach()

            return _worker

        (l0, hg0, wg0), (l1, hg1, wg1), _pg = _run_two_rank_ce(
            monkeypatch,
            _run_rank(0, h0_src, lbl_empty),
            _run_rank(1, h1_src, lbl_valid),
            sp_enabled=False,
        )
        assert call_counts == {0: {"fwd": 1, "bwd": 1}, 1: {"fwd": 1, "bwd": 1}}, model_name
        assert torch.allclose(l0, l1, atol=1e-6, rtol=1e-6), model_name
        assert torch.equal(hg0, torch.zeros_like(hg0)), model_name
        assert torch.equal(wg0, torch.zeros_like(wg0)), model_name
        assert wg1.abs().sum().item() > 0.0, model_name


@pytest.mark.contract
def test_r2_p1_18_chunked_log_probs_sp_semantics_empty_graph_and_logits_to_keep_cpu() -> None:
    """R2-P1-18: log_probs honors sp_enabled, keeps n_valid==0 graph+head crossing, and ignores logits_to_keep on labels."""
    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        _chunked_log_probs as dsv41_chunked_log_probs,
        _install_veomni_deepseek_v41_head_scoring_hook,
    )
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        _chunked_softcapped_log_probs as inkling2_chunked_log_probs,
        _install_veomni_inkling2_head_scoring_hook,
    )

    hidden_dim, vocab_size, softcap = 10, 24, 30.0
    torch.manual_seed(918)
    h_src = torch.randn((1, 6, hidden_dim), dtype=torch.float32)
    # Valid tokens at both position 0 and last position 5 catch any double-shift under sp_enabled=True.
    sp_labels = torch.tensor([[3, -100, 7, 11, -100, 19]], dtype=torch.long)
    all_ignored = torch.full((1, 6), -100, dtype=torch.long)

    for model_name, is_softcap in (("inkling2", True), ("deepseek_v41", False)):
        head = nn.Linear(hidden_dim, vocab_size, bias=False, dtype=torch.float32)
        holder = SimpleNamespace(lm_head=head)
        if model_name == "inkling2":
            _install_veomni_inkling2_head_scoring_hook(holder)  # type: ignore[arg-type]
        else:
            _install_veomni_deepseek_v41_head_scoring_hook(holder)  # type: ignore[arg-type]
        fwd_calls = [0]
        head.register_forward_pre_hook(lambda _m, _i: fwd_calls.__setitem__(0, fwd_calls[0] + 1))

        # 1. sp_enabled=True preserves collator-shifted labels 1:1 without double-shifting.
        h_sp = h_src.detach().clone().requires_grad_(True)
        if is_softcap:
            lp_sp, ent_sp = inkling2_chunked_log_probs(
                h_sp, head, softcap, labels=sp_labels, sp_enabled=True, chunk_size=2
            )
            dense_logits = torch.tanh(F.linear(h_sp, head.weight).float() / softcap) * softcap
        else:
            lp_sp, ent_sp = dsv41_chunked_log_probs(
                h_sp, head, labels=sp_labels, sp_enabled=True, chunk_size=2
            )
            dense_logits = F.linear(h_sp, head.weight).float()
        log_sm = F.log_softmax(dense_logits, dim=-1)
        valid_mask = sp_labels != -100
        safe_tgt = torch.where(valid_mask, sp_labels, torch.zeros_like(sp_labels))
        ref_lp = torch.where(
            valid_mask, log_sm.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1), torch.zeros_like(lp_sp)
        )
        ref_ent = torch.where(
            valid_mask, -(log_sm.exp() * log_sm).sum(dim=-1), torch.zeros_like(lp_sp)
        )
        assert ent_sp is not None
        assert torch.allclose(lp_sp, ref_lp, atol=1e-6, rtol=1e-6), model_name
        assert torch.allclose(ent_sp, ref_ent, atol=1e-6, rtol=1e-6), model_name
        # Confirm token 0 and last token 5 are genuinely non-zero (no double shift).
        assert float(lp_sp[0, 0].detach().abs()) > 0.0 and float(lp_sp[0, 5].detach().abs()) > 0.0

        # 2. All-ignored n_valid==0 crosses lm_head once and keeps autograd graph with 0 grads.
        fwd_before = fwd_calls[0]
        head.zero_grad(set_to_none=True)
        h_ign = h_src.detach().clone().requires_grad_(True)
        if is_softcap:
            lp_ign, ent_ign = inkling2_chunked_log_probs(
                h_ign, head, softcap, labels=all_ignored, sp_enabled=False, chunk_size=2
            )
        else:
            lp_ign, ent_ign = dsv41_chunked_log_probs(
                h_ign, head, labels=all_ignored, sp_enabled=False, chunk_size=2
            )
        assert fwd_calls[0] == fwd_before + 1, f"{model_name}: n_valid==0 must cross lm_head once"
        assert ent_ign is not None
        assert torch.equal(lp_ign, torch.zeros_like(lp_ign))
        assert torch.equal(ent_ign, torch.zeros_like(ent_ign))
        assert lp_ign.requires_grad and ent_ign.requires_grad
        (lp_ign.sum() + ent_ign.sum()).backward()
        assert h_ign.grad is not None and torch.equal(h_ign.grad, torch.zeros_like(h_ign))
        assert head.weight.grad is not None and torch.equal(
            head.weight.grad, torch.zeros_like(head.weight)
        )

    # 3. Model wrapper forward with labels + logits_to_keep=1 must NOT slice hidden_states.
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41Config,
        DeepseekV41TextConfig,
    )
    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        _build_veomni_deepseek_v41_classes,
    )

    dsv_cls = _build_veomni_deepseek_v41_classes()["DeepseekV41ForCausalLM"]
    dsv_cfg = DeepseekV41Config(
        text_config=DeepseekV41TextConfig(
            vocab_size=32,
            hidden_size=16,
            moe_intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=1,
            engram_layer_ids=(),
            vision_enabled=False,
        )
    )
    dsv_model = dsv_cls(dsv_cfg)
    stub_h = torch.randn((1, 5, 16), dtype=torch.float32)

    class _StubDsvBackbone(nn.Module):
        def forward(self, **_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(
                last_hidden_state=stub_h,
                past_key_values=None,
                hidden_states=None,
                attentions=None,
            )

    dsv_model.model = _StubDsvBackbone()
    full_labels = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    out_keep0 = dsv_model.forward(labels=full_labels, logits_to_keep=0)
    out_keep1 = dsv_model.forward(labels=full_labels, logits_to_keep=1)
    assert torch.allclose(out_keep0.loss, out_keep1.loss, atol=1e-6, rtol=1e-6)
    lp_keep0 = dsv_model.forward(labels=full_labels, return_log_probs=True, logits_to_keep=0)
    lp_keep1 = dsv_model.forward(labels=full_labels, return_log_probs=True, logits_to_keep=1)
    assert lp_keep0.fused_linear_aux.log_probs.shape == full_labels.shape
    assert torch.allclose(
        lp_keep0.fused_linear_aux.log_probs,
        lp_keep1.fused_linear_aux.log_probs,
        atol=1e-6,
        rtol=1e-6,
    )

    try:
        from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap
        from invariant_kernel.integrations.veomni.inkling2_modeling import (
            _build_veomni_inkling2_classes,
        )
    except ImportError:
        Inkling2Softcap = None
    if Inkling2Softcap is not None:
        ink_cls = _build_veomni_inkling2_classes()["Inkling2ForCausalLM"]
        ink_stub = SimpleNamespace(
            lm_head=nn.Linear(16, 32, bias=False, dtype=torch.float32),
            logit_softcap=Inkling2Softcap(30.0),
            model=lambda **_kw: SimpleNamespace(
                last_hidden_state=stub_h,
                cache=None,
                hidden_states=None,
                attentions=None,
                image_outputs=None,
                video_outputs=None,
                router_logits=None,
            ),
        )
        _install_veomni_inkling2_head_scoring_hook(ink_stub)  # type: ignore[arg-type]
        ink_out0 = ink_cls.forward(ink_stub, labels=full_labels, logits_to_keep=0)
        ink_out1 = ink_cls.forward(ink_stub, labels=full_labels, logits_to_keep=1)
        assert torch.allclose(ink_out0.loss, ink_out1.loss, atol=1e-6, rtol=1e-6)
        ink_lp0 = ink_cls.forward(
            ink_stub, labels=full_labels, return_log_probs=True, logits_to_keep=0
        )
        ink_lp1 = ink_cls.forward(
            ink_stub, labels=full_labels, return_log_probs=True, logits_to_keep=1
        )
        assert torch.allclose(
            ink_lp0.fused_linear_aux.log_probs,
            ink_lp1.fused_linear_aux.log_probs,
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.contract
def test_r2_p2_5_deepseek_v41_rejects_mismatched_engram_num_embeddings_cpu() -> None:
    """R2-P2-5: DeepseekV41TextConfig raises ValueError on unequal engram_num_embeddings length."""
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41TextConfig,
    )

    with pytest.raises(ValueError, match="engram_num_embeddings length 1 != len\\(engram_layer_ids\\) 2"):
        DeepseekV41TextConfig(
            num_hidden_layers=4,
            engram_layer_ids=(1, 15),
            engram_num_embeddings=(1000,),
        )
    with pytest.raises(ValueError, match="engram_num_embeddings length 2 != len\\(engram_layer_ids\\) 3"):
        DeepseekV41TextConfig(
            num_hidden_layers=4,
            engram_layer_ids=(1, 15, 28),
            engram_num_embeddings=(1000, 2000),
        )
    with pytest.raises(ValueError, match="engram_num_embeddings length 1 != len\\(engram_layer_ids\\) 0"):
        DeepseekV41TextConfig(
            num_hidden_layers=4,
            engram_layer_ids=(),
            engram_num_embeddings=(1000,),
        )

    # Matching lengths retain corresponding capacities after shallow layer filtering.
    cfg_ok = DeepseekV41TextConfig(
        num_hidden_layers=4,
        engram_layer_ids=(1, 15),
        engram_num_embeddings=(1111, 2222),
    )
    assert cfg_ok.engram_layer_ids == [1]
    assert cfg_ok.engram_num_embeddings == [1111]

    # Empty engram_layer_ids with omitted engram_num_embeddings succeeds cleanly.
    cfg_empty = DeepseekV41TextConfig(num_hidden_layers=2, engram_layer_ids=())
    assert cfg_empty.engram_layer_ids == []
    assert cfg_empty.engram_num_embeddings == []

    # R3-P2-1: truncate_model_config_for_shallow_layers rejects mismatched engram_num_embeddings length.
    from tools import bench_veomni_train_standalone as bench

    with pytest.raises(ValueError, match="engram_num_embeddings length"):
        bench.truncate_model_config_for_shallow_layers(
            {
                "model_type": "deepseek_v41",
                "num_hidden_layers": 10,
                "engram_layer_ids": [1, 5],
                "engram_num_embeddings": [1000],
            },
            4,
            model_profile="deepseek_v41",
        )


def test_r3_p0_13_deepseek_v41_scalar_temperature_broadcast_and_mismatch_error() -> None:
    """R3-P0-13: scalar temperature tensor broadcasts to all valid rows; mismatched length raises ValueError."""
    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        _resolve_deepseek_temp_for_rows,
    )

    valid_idx = torch.tensor([0, 2, 3], dtype=torch.long)
    out_scalar = _resolve_deepseek_temp_for_rows(torch.tensor(0.5), valid_idx, n_hidden_rows=4)
    assert isinstance(out_scalar, torch.Tensor)
    assert out_scalar.shape == (3,)
    assert torch.allclose(out_scalar, torch.full((3,), 0.5))

    out_1elem = _resolve_deepseek_temp_for_rows(torch.tensor([0.25]), valid_idx, n_hidden_rows=4)
    assert isinstance(out_1elem, torch.Tensor)
    assert torch.allclose(out_1elem, torch.full((3,), 0.25))

    with pytest.raises(ValueError, match="temperature tensor has 2 elements"):
        _resolve_deepseek_temp_for_rows(torch.tensor([0.5, 0.7]), valid_idx, n_hidden_rows=4)

    # All-ignored (n_valid == 0) FSDP2 probe with per-token (B, S) temperature must succeed
    # without crashing before crossing lm_head, while mismatched length still raises ValueError.
    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        _chunked_ce_loss,
        _chunked_log_probs,
    )

    lm_head = torch.nn.Linear(16, 32, bias=False)
    hidden = torch.randn(2, 4, 16, requires_grad=True)
    all_ignored = torch.full((2, 4), -100, dtype=torch.long)
    per_tok_temp = torch.full((2, 4), 0.7)

    loss_empty = _chunked_ce_loss(hidden, lm_head, labels=all_ignored, temperature=per_tok_temp)
    assert loss_empty.item() == 0.0
    loss_empty.backward()
    assert lm_head.weight.grad is not None and torch.all(lm_head.weight.grad == 0)

    lp_empty, ent_empty = _chunked_log_probs(
        hidden.detach().requires_grad_(True),
        lm_head,
        labels=all_ignored,
        temperature=per_tok_temp,
        compute_entropy=True,
        sp_enabled=False,
    )
    assert lp_empty.shape == (2, 4) and torch.all(lp_empty == 0)
    assert ent_empty is not None and ent_empty.shape == (2, 4) and torch.all(ent_empty == 0)

    with pytest.raises(ValueError, match="temperature tensor has 3 elements"):
        _chunked_ce_loss(
            hidden.detach(),
            lm_head,
            labels=all_ignored,
            temperature=torch.full((3,), 0.7),
        )
