# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from invariant_kernel.integrations.transformers.qwen3_8 import invariant_logprob
from invariant_kernel.kernels.qwen38 import log_softmax as qwen38_log_softmax


ROOT = Path(__file__).resolve().parents[2]


def test_qwen38_logprob_contract_matches_checkpoint_vocab() -> None:
    assert qwen38_log_softmax.QWEN38_VOCAB_SIZE == 248_320
    assert qwen38_log_softmax.QWEN38_LOGPROB_BLOCK_SIZE == 1024


def test_qwen38_logprob_preserves_bf16_and_vllm_reduction_order() -> None:
    from invariant_kernel.kernels.common.logprob import (
        dispatch as _logprob_dispatch,
        sm100_selected as _sm100_selected_logprob,
    )

    source = inspect.getsource(qwen38_log_softmax)
    dispatch_source = inspect.getsource(_logprob_dispatch)
    core_source = inspect.getsource(_sm100_selected_logprob)
    kernel = core_source[core_source.index("def _sm100_selected_logprob_kernel") :]

    assert kernel.index('max_val = float("-inf")') < kernel.index(
        "max_val = max_val.to(tl.float32)"
    )
    assert kernel.index("max_val = max_val.to(tl.float32)") < kernel.index(
        "se = 0.0"
    )
    assert kernel.index("se = 0.0") < kernel.index(
        "lse = tl.log(se)"
    )
    assert "sm100_token_logprobs" in source
    assert "require_bf16_or_fp32=True" in source
    assert "logits_2d = logits.contiguous()" in dispatch_source
    assert "logits.reshape(-1, logits.shape[-1]).float()" not in source
    assert "logits.reshape(-1, logits.shape[-1]).float()" not in dispatch_source
    assert (
        "logits.dtype is not torch.bfloat16 and logits.dtype is not torch.float32"
        in dispatch_source
    )


def test_qwen38_direct_logprob_rejects_non_b200_cpu() -> None:
    logits = torch.empty((1, 248_320), dtype=torch.bfloat16)
    token_ids = torch.zeros((1, 1), dtype=torch.int64)
    with pytest.raises(RuntimeError, match="B200/SM100"):
        qwen38_log_softmax.qwen38_token_logprobs(logits, token_ids)


def test_qwen38_hf_adapter_uses_shared_f_forward_only() -> None:
    from invariant_kernel.integrations.transformers import _invariant_logprob_base

    adapter = inspect.getsource(invariant_logprob)
    base_source = inspect.getsource(_invariant_logprob_base)
    exports = (
        ROOT / "src/invariant_kernel/integrations/transformers/qwen3_8/__init__.py"
    ).read_text(encoding="utf-8")
    vllm_plugin = (
        ROOT / "src/invariant_kernel/integrations/vllm/qwen3_8/tp.py"
    ).read_text(encoding="utf-8")

    assert "qwen38_selected_logprobs" in adapter
    assert "build_verl_logprob_adapter" in adapter
    assert "provider_loader()(logits.detach(), labels)" in base_source
    assert "selected_logprob_logits_vjp" in base_source
    assert "selected_logprob_first_order_vjp" in base_source
    assert "install_qwen38_invariant_logprobs" in exports
    assert "qwen38_logprob" not in vllm_plugin


def test_qwen38_logprob_backward_accepts_minimal_ctx_and_matches_exact_vjp() -> None:
    torch.manual_seed(11)
    logits = torch.randn((3, 16), dtype=torch.bfloat16)
    labels = torch.tensor([1, 7, 15], dtype=torch.int64)
    dlp = torch.randn((3,), dtype=torch.float32)

    class _MinCtx:
        saved_tensors = (logits, labels)

    grad_logits, grad_labels = invariant_logprob._InvariantSelectedLogprobs.backward(_MinCtx(), dlp)
    assert grad_labels is None
    assert grad_logits is not None and grad_logits.shape == logits.shape and grad_logits.dtype is torch.bfloat16
    probs = torch.softmax(logits.float(), dim=-1)
    expected = -probs * dlp[:, None]
    expected.scatter_add_(1, labels[:, None], dlp[:, None])
    assert torch.equal(grad_logits, expected.to(torch.bfloat16))


def test_qwen38_logprob_backward_uses_vjp_under_grad_enabled_when_detached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[tuple[int, int]] = []

    class _FakeCudaLogits:
        is_cuda = True
        shape = (2, 248_320)
        dtype = torch.bfloat16
        requires_grad = False

        def reshape(self, *shape: int) -> "_FakeCudaLogits":
            return self

    class _FakeViewOut:
        def view(self, shape: tuple[int, ...]) -> str:
            return f"vjp:{shape}"

    def _fake_vjp(logits: object, labels: torch.Tensor, grad_selected: torch.Tensor) -> _FakeViewOut:
        called.append((int(labels.numel()), int(grad_selected.numel())))
        return _FakeViewOut()

    import invariant_kernel.kernels.common.logprob.softmax_backward as vjp_mod

    monkeypatch.setattr(vjp_mod, "selected_logprob_logits_vjp", _fake_vjp)

    class _MinCtx:
        saved_tensors = (_FakeCudaLogits(), torch.tensor([3, 9], dtype=torch.int64))

    with torch.enable_grad():
        out_grad, label_grad = invariant_logprob._InvariantSelectedLogprobs.backward(
            _MinCtx(), torch.tensor([0.5, -1.25], dtype=torch.float32)
        )
    assert called == [(2, 2)]
    assert out_grad == "vjp:(2, 248320)"
    assert label_grad is None


def test_qwen38_fsdp_preserves_ungrouped_rms_norm_parity_with_hf_and_rollout() -> None:
    import invariant_kernel.integrations.verl.qwen3_8.fsdp as q38_fsdp

    assert not hasattr(q38_fsdp, "install_qwen38_rms_norm_hf_forward")
    assert not hasattr(q38_fsdp, "_Qwen38ZeroCenteredNorm")


def test_qwen38_head_chunk_planner_and_sm100_spec_selection() -> None:
    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import _plan_head_chunks
    from invariant_kernel.kernels.qwen38.linear_sm100 import (
        QWEN38_HEAD_SHAPE,
        select_qwen38_head_spec,
    )

    assert QWEN38_HEAD_SHAPE == (248_320, 2560)
    # Non-256-aligned M > 256 routes to deep_gemm to avoid 256x256 tile quantization cliffs.
    assert select_qwen38_head_spec(1) == "L_64x8_s12_t2"
    assert select_qwen38_head_spec(1024) == "Q_256x256_c21_clc_z8H_s7e1_wLast"
    assert select_qwen38_head_spec(1025) == "deep_gemm"
    assert select_qwen38_head_spec(2048) == "Q_sw_256x256_k64_c21_clc_z8N_s6e2"
    assert select_qwen38_head_spec(2049) == "deep_gemm"

    # Tail absorption eliminates 1024 -> 1025 extra-chunk cliff.
    assert _plan_head_chunks(1024, 1024, mode="forward") == [(0, 1024)]
    assert _plan_head_chunks(1025, 1024, mode="forward") == [(0, 1025)]
    assert _plan_head_chunks(1025, 1024, mode="backward") == [(0, 1025)]
    assert _plan_head_chunks(8193, 1024, mode="forward")[-1] == (7168, 8193)
    assert _plan_head_chunks(16385, 1024, mode="forward")[-1] == (15360, 16385)
    assert _plan_head_chunks(65536, 1024, mode="forward")[0] == (0, 2048)
    assert _plan_head_chunks(262144, 1024, mode="forward")[0] == (0, 4096)
