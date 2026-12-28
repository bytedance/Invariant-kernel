# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU & live-HF tests for Inkling-2-Small HF/VeOmni 0-ULP operator integration."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
    ScoringRequest,
    score_hidden_rows,
)
from invariant_kernel.integrations.transformers.inkling2.invariant_logprob import (
    INKLING2_FINAL_LOGIT_SOFTCAP,
    apply_inkling2_logit_softcap_fp32,
)
from invariant_kernel.integrations.transformers.inkling2.modeling import (
    _inkling2_experts_forward,
    inkling2_fp32_out_linear_autograd,
    inkling2_row_parallel_linear_forward,
    is_inkling2_fp32_buffer_name,
    is_inkling2_fp32_param_name,
    is_inkling2_fp32_state_name,
)
from invariant_kernel.integrations.veomni._common import (
    _COLOCATED_ROLLOUT_EP_MODEL_TYPES,
)
from invariant_kernel.integrations.veomni.inkling2 import (
    _INKLING2_FP8_SPEC,
    _INKLING2_SPEC,
    _estimate_inkling2_flops,
    _freeze_inkling2_before_forward,
    _inkling2_active_linear_params,
    _inkling2_sleep_preserve_patterns,
    _is_inkling2_frozen_param_name,
    install_inkling2_flops_counter_patch,
    install_inkling2_veomni_forward,
    is_inkling2_config,
)
from invariant_kernel.integrations.veomni.inkling2_modeling import (
    _chunked_softcapped_ce_loss,
)
from invariant_kernel.kernels.inkling2.moe import (
    inkling2_moe_autograd,
)
from invariant_kernel.kernels.inkling2.router import (
    inkling2_moe_router,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_SKIP_NO_INKLING2_HF = "transformers.models.inkling2 not installed in this environment"


def _has_inkling2_hf() -> bool:
    try:
        from transformers.models.inkling2.modeling_inkling2 import (  # noqa: F401
            Inkling2ForConditionalGeneration,
        )

        return True
    except Exception:
        return False


def test_inkling2_hf_package_is_strictly_acyclic():
    """integrations/transformers/inkling2 must never import veomni, verl, or vllm."""
    pkg_dir = REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "transformers" / "inkling2"
    forbidden = {"veomni", "verl", "vllm"}
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in forbidden, f"{py_file.name} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in forbidden, f"{py_file.name} imports forbidden {node.module}"


def test_inkling2_fp32_and_frozen_param_classifiers():
    assert is_inkling2_fp32_param_name("model.language_model.layers.3.attention_input.query")
    assert is_inkling2_fp32_param_name("model.language_model.layers.0.mlp_input.query")
    assert is_inkling2_fp32_param_name("model.language_model.final_input.query")
    assert is_inkling2_fp32_param_name("model.language_model.layers.5.mlp.gate.weight")
    assert is_inkling2_fp32_param_name(
        "model.language_model.layers.0.post_attention_convolution.conv1d.weight"
    )
    assert is_inkling2_fp32_param_name(
        "model.language_model.layers.0.post_mlp_convolution.conv1d.weight"
    )
    assert is_inkling2_fp32_param_name(
        "model.language_model.layers.0.self_attn.k_proj.sconv.conv1d.weight"
    )
    assert not is_inkling2_fp32_param_name(
        "model.language_model.layers.5.self_attn.k_proj.sconv.static_weight"
    )
    assert not is_inkling2_fp32_param_name("model.language_model.layers.0.mlp.experts.gate_up_proj")
    assert not is_inkling2_fp32_param_name("lm_head.weight")

    assert is_inkling2_fp32_buffer_name(
        "model.language_model.layers.2.mlp.gate.e_score_correction_bias"
    )
    assert is_inkling2_fp32_state_name(
        "model.language_model.layers.2.mlp.gate.e_score_correction_bias"
    )
    assert _is_inkling2_frozen_param_name("model.vision_tower.layers.0.self_attn.q_proj.weight")
    assert _is_inkling2_frozen_param_name("visual.blocks.0.attn.qkv_proj.weight")
    assert not _is_inkling2_frozen_param_name("model.language_model.layers.0.mlp.experts.down_proj")


def test_inkling2_veomni_spec_and_colocated_ep_registration():
    assert "inkling2" in _COLOCATED_ROLLOUT_EP_MODEL_TYPES
    assert "inkling2_text" in _COLOCATED_ROLLOUT_EP_MODEL_TYPES
    assert _INKLING2_SPEC.export_trainable_only is True
    assert _INKLING2_SPEC.colocated_ep_3d_refit is True
    assert _INKLING2_SPEC.extra_parallel_stream_load is True
    assert _INKLING2_SPEC.supports_expert_parallel is True
    assert _INKLING2_FP8_SPEC.candidate_name == "inkling2-veomni-invariant-fp8"

    vlm_cfg = SimpleNamespace(model_type="inkling2", vision_config=SimpleNamespace(hidden_size=1024))
    text_cfg = SimpleNamespace(model_type="inkling2_text", vision_config=None)
    assert is_inkling2_config(vlm_cfg)
    assert is_inkling2_config(text_cfg)
    assert not is_inkling2_config(SimpleNamespace(model_type="glm_moe_dsa"))

    patterns = _inkling2_sleep_preserve_patterns(vlm_cfg, {})
    assert "visual.*" in patterns
    assert _inkling2_sleep_preserve_patterns(vlm_cfg, {"language_model_only": True}) == []
    assert _inkling2_sleep_preserve_patterns(text_cfg, {}) == []


def test_inkling2_flops_counter_matches_roofline():
    full_cfg = SimpleNamespace(
        model_type="inkling2",
        text_config=SimpleNamespace(
            model_type="inkling2_text",
            hidden_size=4608,
            num_hidden_layers=48,
            local_layer_ids=[i for i in range(48) if (i + 1) % 6 != 0],
            num_attention_heads=48,
            num_key_value_heads=8,
            head_dim=128,
            swa_num_attention_heads=48,
            swa_num_key_value_heads=8,
            swa_head_dim=128,
            sliding_window_size=1024,
            d_rel=16,
            sconv_kernel_size=4,
            n_routed_experts=384,
            num_experts_per_tok=8,
            moe_intermediate_size=2304,
            vocab_size=201_024,
            unpadded_vocab_size=200_058,
        ),
    )
    trainable_n, num_local, num_full = _inkling2_active_linear_params(full_cfg)
    assert (num_local, num_full) == (40, 8)
    assert 18.8e9 < trainable_n < 18.95e9

    # Roofline basis: ~117.16 GF/tok @ 4K, ~118.46 GF/tok @ 8K, ~121.07 GF/tok @ 16K
    tflops_4k = _estimate_inkling2_flops(full_cfg, 4096, [4096], 1.0)
    gf_per_tok_4k = tflops_4k * 1e3 / 4096.0
    assert 116.5 <= gf_per_tok_4k <= 117.8

    tflops_16k = _estimate_inkling2_flops(full_cfg, 16384, [16384], 1.0)
    gf_per_tok_16k = tflops_16k * 1e3 / 16384.0
    assert 120.4 <= gf_per_tok_16k <= 121.7

    # Registration is idempotent when verl is installed
    install_inkling2_flops_counter_patch()
    try:
        from verl.utils import flops_counter as verl_fc

        assert verl_fc.ESTIMATE_FUNC.get("inkling2") is _estimate_inkling2_flops
        assert verl_fc.ESTIMATE_FUNC.get("inkling2_text") is _estimate_inkling2_flops
    except Exception:
        pass


def test_inkling2_fp32_softcap_and_chunked_scoring_autograd():
    torch.manual_seed(0)
    hidden = torch.randn(1, 7, 64, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(128, 64, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.long)
    labels = torch.randint(0, 128, (7,), dtype=torch.long)

    # Dense FP32 reference
    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    z_ref = inkling2_fp32_out_linear_autograd(hidden_ref, weight_ref)
    assert z_ref.dtype is torch.float32
    logits_ref = apply_inkling2_logit_softcap_fp32(z_ref, INKLING2_FINAL_LOGIT_SOFTCAP)
    assert logits_ref.dtype is torch.float32
    assert float(logits_ref.detach().abs().max()) <= INKLING2_FINAL_LOGIT_SOFTCAP + 1e-5
    lp_ref = F.log_softmax(logits_ref[0], dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
    lp_ref.sum().backward()

    # Chunked scoring with chunk_size=3 (non-divisible tail!)
    req = ScoringRequest(
        indices=indices,
        labels=labels,
        temperatures=1.0,
        calculate_entropy=True,
        chunk_size=3,
    )
    out = score_hidden_rows(hidden, weight, req, softcap=INKLING2_FINAL_LOGIT_SOFTCAP)
    assert torch.allclose(out["log_probs"], lp_ref, atol=1e-5, rtol=1e-5)
    out["log_probs"].sum().backward()
    assert hidden.grad is not None and weight.grad is not None
    assert torch.allclose(hidden.grad.float(), hidden_ref.grad.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(weight.grad.float(), weight_ref.grad.float(), atol=1e-2, rtol=1e-2)


def test_inkling2_tp_tree_router_and_situ_moe_cpu():
    torch.manual_seed(1)
    x = torch.randn(4, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=True)
    for leaves in (1, 2, 4, 8):
        y = inkling2_row_parallel_linear_forward(x, w, tp_tree_leaves=leaves)
        assert y.shape == (4, 16)
        assert y.dtype is torch.bfloat16
        y.float().sum().backward()
        assert x.grad is not None and w.grad is not None
        x.grad = None
        w.grad = None

    # Verify deterministic lower-expert-ID tie-break on canonical router
    w_zero = torch.zeros(16, 32, dtype=torch.float32)
    bias_zero = torch.zeros(16, dtype=torch.float32)
    topk_w, topk_ids = inkling2_moe_router(
        x.detach(), w_zero, bias_zero, top_k=8, route_scale=8.0
    )
    assert torch.equal(topk_ids[0], torch.arange(8, dtype=torch.int32))
    assert torch.allclose(topk_w.sum(dim=-1), torch.full((4,), 8.0), atol=1e-5)

    # Verify canonical CPU SiTU MoE autograd with EP tree combine path (K=8, ep_tree_leaves=4)
    w13 = torch.randn(16, 32, 32, dtype=torch.bfloat16)
    w2 = torch.randn(16, 32, 16, dtype=torch.bfloat16)
    out_ep4 = inkling2_moe_autograd(
        x.detach(), w13, w2, topk_w, topk_ids, ep_tree_leaves=4
    )
    assert out_ep4.shape == (4, 32) and torch.isfinite(out_ep4).all()


def test_inkling2_freeze_before_forward_and_sleep_preserve_hygiene():
    """Anti-regression for P0-1 (_freeze_inkling2_before_forward dict return) & P1-3 (no cross-model private imports)."""
    vision = torch.nn.Linear(8, 8)
    inner = torch.nn.Module()
    inner.vision_tower = vision
    wrapper = torch.nn.Module()
    wrapper.model = inner

    assert all(p.requires_grad for p in vision.parameters())
    stats = _freeze_inkling2_before_forward(wrapper, is_ref=False)
    assert isinstance(stats, dict)
    assert stats["frozen_vision_tower_parameters"] == 72
    assert stats["trainable_vision_tower_parameters"] == 0
    assert all(not p.requires_grad for p in vision.parameters())

    # P1-3: integrations/veomni/inkling2.py and shared patch_verl_vllm_invariant_runtime
    # must import sleep_preserve publicly, never from qwen3_8.worker.
    import inspect
    from invariant_kernel.integrations.veomni._common import (
        patch_verl_vllm_invariant_runtime,
    )

    src = (
        REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "veomni" / "inkling2.py"
    ).read_text(encoding="utf-8")
    runtime_src = inspect.getsource(patch_verl_vllm_invariant_runtime)
    assert "verl.qwen3_8.worker" not in src
    assert "verl.qwen3_8.worker" not in runtime_src
    assert "invariant_kernel.integrations.verl.sleep_preserve" in runtime_src


def test_inkling2_experts_forward_routes_ep_gt_1_to_ep_all2all(monkeypatch):
    """Anti-regression for P0-3: EP > 1 training routes to inkling2_ep_all2all_moe before inkling2_moe_autograd."""
    from invariant_kernel.integrations.transformers.inkling2 import modeling as hf_mod

    called: dict[str, object] = {}

    def _fake_ep_all2all(x, w13, w2, weights, ids, **kwargs):
        called["fn"] = "ep_all2all"
        called["kwargs"] = kwargs
        return x

    def _fail_single_rank(*_args, **_kwargs):
        raise AssertionError("EP > 1 must never fall into single-rank inkling2_moe_autograd")

    monkeypatch.setattr(hf_mod, "inkling2_ep_all2all_moe", _fake_ep_all2all)
    monkeypatch.setattr(hf_mod, "inkling2_moe_autograd", _fail_single_rank)

    fake_group = object()
    experts = torch.nn.Module()
    experts.num_experts = 16
    experts.gate_up_proj = torch.nn.Parameter(torch.zeros(4, 16, 8, dtype=torch.bfloat16))
    experts.down_proj = torch.nn.Parameter(torch.zeros(4, 8, 8, dtype=torch.bfloat16))
    experts._inkling2_ep_state_fn = lambda: (4, 1, fake_group)
    experts._inkling2_fp8_w8a8 = True
    experts._inkling2_fp8_use_ue8m0 = True
    experts._inkling2_ep_tree_leaves = 8

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    x = torch.zeros(3, 8, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    ids = torch.zeros(3, 8, dtype=torch.int32)
    wts = torch.ones(3, 8, dtype=torch.float32)
    out = _inkling2_experts_forward(experts, x, ids, wts)
    assert out is x
    assert called["fn"] == "ep_all2all"
    assert called["kwargs"]["ep_group"] is fake_group
    assert called["kwargs"]["fp8_w8a8"] is True
    assert called["kwargs"]["ep_tree_leaves"] == 8


def test_inkling2_chunked_softcapped_ce_loss_no_host_sync_and_all_ignored():
    """Anti-regression for P2-4: _chunked_softcapped_ce_loss avoids .item() sync and handles all-ignored chunks."""
    src = (
        REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "veomni" / "inkling2_modeling.py"
    ).read_text(encoding="utf-8")
    fn_block = src.split("def _chunked_softcapped_ce_loss", 1)[1].split("def _chunked_softcapped_log_probs", 1)[0]
    assert ".item()" not in fn_block

    torch.manual_seed(7)
    lm_head = torch.nn.Linear(16, 32, bias=False)
    h = torch.randn(1, 10, 16, requires_grad=True)
    # Chunk 1 (tokens 0..3) all ignored, Chunk 2 (tokens 4..7) mixed, Chunk 3 (8..9) valid
    shift_labels = torch.tensor([[-100, -100, -100, -100, 3, -100, 7, 11, 2, 19]], dtype=torch.long)
    loss_chunked = _chunked_softcapped_ce_loss(
        h, lm_head, 30.0, shift_labels=shift_labels, chunk_size=4
    )
    logits = torch.tanh(lm_head(h.reshape(-1, 16)).float() / 30.0) * 30.0
    loss_dense = F.cross_entropy(logits, shift_labels.reshape(-1), ignore_index=-100, reduction="mean")
    assert torch.allclose(loss_chunked, loss_dense, atol=1e-6, rtol=1e-6)
    loss_chunked.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # All-ignored batch yields exact 0.0 (no NaN)
    all_ign = torch.full((1, h.shape[1]), -100, dtype=torch.long)
    loss_zero = _chunked_softcapped_ce_loss(
        h.detach(), lm_head, 30.0, shift_labels=all_ign, chunk_size=3
    )
    assert float(loss_zero) == 0.0 and torch.isfinite(loss_zero)


@pytest.mark.skipif(not _has_inkling2_hf(), reason=_SKIP_NO_INKLING2_HF)
def test_inkling2_live_hf_veomni_forward_backward_checkpointing_and_multimodal():
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2ForConditionalGeneration,
    )

    torch.manual_seed(42)
    cfg = Inkling2Config(
        text_config={
            "vocab_size": 256,
            "unpadded_vocab_size": 240,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_layers_per_attn_res_block": 6,
            "local_layer_ids": [0, 1, 2, 3, 4],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 16,
            "sliding_window_size": 8,
            "rel_extent": 8,
            "d_rel": 4,
            "n_routed_experts": 16,
            "num_local_experts": 16,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 32,
            "intermediate_size": 32,
            "final_logit_softcapping": 30.0,
            "log_scaling_n_floor": 8,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "posemb_grid_size": 4,
            "projection_hidden_dim": 64,
            "text_hidden_size": 64,
        },
        image_token_id=200,
    )
    model = Inkling2ForConditionalGeneration(cfg).to(dtype=torch.bfloat16)
    # Restore strict FP32 params as HF from_pretrained does
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_inkling2_fp32_param_name(name):
                param.data = param.data.to(torch.float32)
        for name, buf in model.named_buffers():
            if is_inkling2_fp32_buffer_name(name):
                buf.data = buf.data.to(torch.float32)

    census = install_inkling2_veomni_forward(
        model,
        strict=False,
        fp8_w8a8=False,
        tp_tree_leaves=2,
        ep_tree_leaves=2,
    )
    assert census["layers"] == 6
    assert census["sliding_layers"] == 5
    assert census["full_layers"] == 1
    assert census["sparse_moe_layers"] == 6
    assert census["attn_res_queries"] == 12
    assert census["vision_frozen"] is True
    assert all(not p.requires_grad for p in model.model.vision_tower.parameters())

    # FP32 preservation survives model.to(dtype=torch.bfloat16)
    model.to(dtype=torch.bfloat16)
    for name, param in model.named_parameters():
        if is_inkling2_fp32_param_name(name):
            assert param.dtype is torch.float32, f"{name} lost FP32 across .to(bf16)"

    # 1. Text forward + backward (uncheckpointed vs tuple-unpacked checkpointing)
    input_ids = torch.randint(0, 180, (2, 10), dtype=torch.long)
    attention_mask = torch.ones((2, 10), dtype=torch.long)
    attention_mask[1, 7:] = 0  # right-padded row

    model.train()
    out_plain = model(input_ids=input_ids, attention_mask=attention_mask)
    assert out_plain.logits.dtype is torch.float32
    assert out_plain.logits.shape == (2, 10, 240)
    assert float(out_plain.logits.detach().abs().max()) <= 30.0 + 1e-5

    # Enable gradient checkpointing and verify bitwise identical forward + full backward
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out_ckpt = model(input_ids=input_ids, attention_mask=attention_mask)
    assert torch.equal(out_plain.logits, out_ckpt.logits)

    loss = out_ckpt.logits[:, :7, :].sum()
    loss.backward()

    # Key trainable parameters received finite gradients; frozen ViT got None
    assert model.lm_head.weight.grad is not None and torch.isfinite(model.lm_head.weight.grad).all()
    assert model.model.language_model.final_input.query.grad is not None
    assert model.model.language_model.layers[0].mlp.experts.gate_up_proj.grad is not None
    assert model.model.language_model.layers[5].self_attn.k_proj.sconv.weight_proj.weight.grad is not None
    assert all(p.grad is None for p in model.model.vision_tower.parameters())

    # 2. Chunked scoring hook matches dense logits exactly
    model.eval()
    valid_indices = torch.arange(17, dtype=torch.long)  # 10 + 7 unpadded tokens
    labels = torch.randint(0, 240, (17,), dtype=torch.long)
    req = ScoringRequest(indices=valid_indices, labels=labels, temperatures=1.0, chunk_size=5)
    with torch.no_grad():
        scored = model(input_ids=input_ids, attention_mask=attention_mask, _inkling2_scoring=req)
    flat_logits = torch.cat([out_plain.logits[0, :10], out_plain.logits[1, :7]], dim=0)
    expected_lp = F.log_softmax(flat_logits, dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
    assert torch.allclose(scored["inkling2_scores"]["log_probs"], expected_lp, atol=1e-5, rtol=1e-5)

    # 3. Multimodal forward with frozen ViT
    mm_ids = torch.randint(0, 180, (1, 12), dtype=torch.long)
    mm_ids[0, 2:6] = 200  # 4 image tokens = (1, 2, 2)
    grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)
    pixel_values = torch.randn(4, 8, 8, 3, dtype=torch.bfloat16)
    with torch.no_grad():
        mm_out = model(input_ids=mm_ids, pixel_values=pixel_values, image_grid_thw=grid_thw)
    assert mm_out.logits.shape == (1, 12, 240)
    assert torch.isfinite(mm_out.logits).all()

    # 4. Re-installing install_inkling2_veomni_forward must preserve VeOmni row metadata
    #    and keep padded B=1 vs B=3 logits bitwise identical across toggles.
    census_fp8 = install_inkling2_veomni_forward(
        model,
        strict=False,
        fp8_w8a8=True,
        tp_tree_leaves=2,
        ep_tree_leaves=2,
    )
    assert census_fp8["fp8_w8a8_experts"] is True
    census_re = install_inkling2_veomni_forward(
        model,
        strict=False,
        fp8_w8a8=False,
        tp_tree_leaves=2,
        ep_tree_leaves=2,
    )
    assert census_re["fp8_w8a8_experts"] is False
    text_mod = model.model.language_model
    assert getattr(text_mod, "_inkling2_veomni_row_metadata_installed", False) is True
    ids_1 = input_ids[:1]
    mask_1 = torch.ones_like(ids_1)
    ids_3 = torch.cat([ids_1, torch.randint(0, 180, (2, 10), dtype=torch.long)], dim=0)
    mask_3 = torch.ones((3, 10), dtype=torch.long)
    mask_3[2, 6:] = 0
    with torch.no_grad():
        out_re_1 = model(input_ids=ids_1, attention_mask=mask_1).logits[0]
        out_re_3 = model(input_ids=ids_3, attention_mask=mask_3).logits[0]
    assert torch.equal(out_re_1, out_re_3)


def test_inkling2_tiny_spec_fp32_predicate_covers_all_static_sconv_and_buffers() -> None:
    """Anti-regression (SM100 P0-C): tiny_models._inkling2_is_fp32_name delegates to canonical FP32 predicates."""
    import sys

    tests_dir = str(REPO_ROOT / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from _abi.tiny_models import INKLING2_TINY_SPEC, _inkling2_is_fp32_name

    must_be_fp32 = (
        "model.language_model.layers.0.attention_input.query",
        "model.language_model.layers.0.mlp_input.query",
        "model.language_model.final_input.query",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.gate.e_score_correction_bias",
        "model.language_model.layers.0.post_attention_convolution.conv1d.weight",
        "model.language_model.layers.0.post_mlp_convolution.conv1d.weight",
        "model.language_model.layers.0.self_attn.k_proj.sconv.conv1d.weight",
        "model.language_model.layers.0.self_attn.v_proj.sconv.conv1d.weight",
    )
    for name in must_be_fp32:
        assert _inkling2_is_fp32_name(name) is True, f"Missing FP32 preservation for {name}"
        assert INKLING2_TINY_SPEC.fp32_param_predicate(name) is True
        assert _inkling2_is_fp32_name(name) == is_inkling2_fp32_state_name(name)

    assert _inkling2_is_fp32_name("model.language_model.layers.0.mlp.experts.gate_up_proj") is False
    assert _inkling2_is_fp32_name("model.language_model.layers.5.self_attn.k_proj.sconv.static_weight") is False

    if _has_inkling2_hf():
        cfg = INKLING2_TINY_SPEC.build_config()
        m = INKLING2_TINY_SPEC.build_hf_model(cfg)
        m.to(dtype=torch.bfloat16)
        INKLING2_TINY_SPEC.init_weights(m, 42)
        census = install_inkling2_veomni_forward(m, strict=False, fp8_w8a8=False)
        assert census["layers"] == 6


def test_inkling2_register_veomni_modeling_bootstraps_verl_compat(monkeypatch) -> None:
    """Anti-regression (SM100 P0-D): register_inkling2_veomni_modeling installs VeRL/VeOmni compat first."""
    import importlib
    import sys

    from invariant_kernel.integrations.veomni import compat as compat_mod
    from invariant_kernel.integrations.veomni import inkling2_modeling as im_mod

    if importlib.util.find_spec("veomni") is None:
        return

    called = {"compat": 0}
    orig_compat = compat_mod.install_veomni_verl_compat

    def _wrapped_compat() -> dict[str, bool]:
        called["compat"] += 1
        return orig_compat()

    monkeypatch.setattr(compat_mod, "install_veomni_verl_compat", _wrapped_compat)
    saved = sys.modules.pop("veomni.models.checkpoint_tensor_loading", None)
    try:
        status = im_mod.register_inkling2_veomni_modeling()
        assert called["compat"] == 1
        assert status["veomni_registry_inkling2"] is True
        assert status["veomni_registry_inkling2_text"] is True
        if importlib.util.find_spec("verl") is not None:
            assert status["verl_vl_type_registered"] is True
        assert "veomni.models.checkpoint_tensor_loading" in sys.modules
    finally:
        if saved is not None and "veomni.models.checkpoint_tensor_loading" not in sys.modules:
            sys.modules["veomni.models.checkpoint_tensor_loading"] = saved


def test_inkling2_attention_build_flat_positions_broadcasts_1d_and_batch1() -> None:
    """Anti-regression (SM100 P1-D): _build_flat_positions broadcasts (1, S)/(S,) for B > 1."""
    from invariant_kernel.integrations.transformers.inkling2.attention import (
        _build_flat_positions,
    )
    from invariant_kernel.integrations.transformers.inkling2.row_metadata import (
        prepare_rows,
    )

    pos_1s = torch.arange(17, dtype=torch.long).unsqueeze(0)
    pos_1d = torch.arange(17, dtype=torch.long)

    flat_1s, cu_1s, max_1s = _build_flat_positions(None, pos_1s, batch=3, seq_len=17, device=torch.device("cpu"))
    assert tuple(flat_1s.shape) == (51,)
    assert max_1s == 17
    assert cu_1s.tolist() == [0, 17, 34, 51]
    assert flat_1s.tolist() == list(range(17)) * 3

    flat_1d, _, _ = _build_flat_positions(None, pos_1d, batch=3, seq_len=17, device=torch.device("cpu"))
    assert torch.equal(flat_1d, flat_1s)

    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        _right_padded_lengths,
    )

    mask = torch.ones((3, 17), dtype=torch.long)
    mask[2, 11:] = 0
    rows = prepare_rows(mask, 3, 17, torch.device("cpu"), validator=_right_padded_lengths)
    flat_r, cu_r, max_r = _build_flat_positions(rows, pos_1s, batch=3, seq_len=17, device=torch.device("cpu"))
    assert tuple(flat_r.shape) == (45,)
    assert max_r == 17
    assert cu_r.tolist() == [0, 17, 34, 45]
    assert flat_r.tolist() == list(range(17)) + list(range(17)) + list(range(11))


def test_kernel_benchmark_git_revision_archive_fallback(tmp_path: Path) -> None:
    """Anti-regression (SM100 P1-E): _git_revision falls back to .inkling2_commit or 'archive'."""
    from tools.kernel_benchmark.campaign import _git_revision

    assert _git_revision(tmp_path) == "archive"
    (tmp_path / ".inkling2_commit").write_text("6adaad86a8b5ea03ea72712b78f7f1d558d17abd\n", encoding="utf-8")
    assert _git_revision(tmp_path) == "6adaad86a8b5ea03ea72712b78f7f1d558d17abd"


def _synthetic_inkling2_prod_config(*, num_hidden_layers: int = 48) -> dict[str, object]:
    """Build exact Inkling-2-Small config dict (48L Full or 6L Tier-B) for standalone SFT tests."""
    local_ids = [idx for idx in range(num_hidden_layers) if ((idx + 1) % 6) != 0]
    return {
        "model_type": "inkling2",
        "architectures": ["Inkling2ForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2_text",
            "hidden_size": 4608,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 48,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "sliding_window_size": 1024,
            "d_rel": 16,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 6,
            "local_layer_ids": local_ids,
            "n_routed_experts": 384,
            "n_shared_experts": 0,
            "num_experts_per_tok": 8,
            "intermediate_size": 2304,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "final_logit_softcapping": 30.0,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
        },
        "vision_config": {
            "hidden_size": 1536,
            "num_hidden_layers": 23,
            "num_attention_heads": 16,
        },
    }


def test_bench_veomni_train_standalone_inkling2_profile_flops_and_dry_run(tmp_path: Path) -> None:
    """Verify Inkling-2 profile auto-detection, 48L & 6L Tier-B 6N/8N FLOPs, and --dry-run plans."""
    import json

    from tools import bench_veomni_train_standalone as bench

    assert bench.PROFILE_DEFAULT_MODELS["inkling2"] == "./models/Inkling-2-Small-MXFP8"
    assert bench.PROFILE_DEFAULT_EP["inkling2"] == 8
    assert bench.PROFILE_FULL_LAYER_COUNTS["inkling2"] == 48
    assert bench._supports_ep("inkling2", "invariant_veomni_fp8") is True
    assert bench._supports_ep("inkling2", "invariant_veomni") is True
    assert bench._supports_ep("inkling2", "native_veomni") is True
    assert bench._uses_remove_padding("inkling2", "invariant_veomni_fp8") is True
    assert bench._uses_remove_padding("inkling2", "native_veomni") is False

    # Path-based auto detection AND opaque-directory config.json model_type auto detection.
    assert bench._infer_model_profile_with_config("./models/Inkling-2-Small-MXFP8", "auto") == "inkling2"

    ckpt_48l = tmp_path / "prod_48l_opaque"
    ckpt_48l.mkdir()
    cfg_48l = _synthetic_inkling2_prod_config(num_hidden_layers=48)
    (ckpt_48l / "config.json").write_text(json.dumps(cfg_48l), encoding="utf-8")

    ckpt_6l = tmp_path / "tierb_6l_opaque"
    ckpt_6l.mkdir()
    cfg_6l = _synthetic_inkling2_prod_config(num_hidden_layers=6)
    (ckpt_6l / "config.json").write_text(json.dumps(cfg_6l), encoding="utf-8")

    assert bench._infer_model_profile_with_config(str(ckpt_48l), "auto") == "inkling2"
    assert bench._infer_model_profile_with_config(str(ckpt_6l), "auto") == "inkling2"

    # Full 48L (40 SWA + 8 Global) active params & 6N/8N FLOPs matching roofline.md & VeRL FlopsCounter.
    for seq_len, expected_gf in ((4096, 117.11), (8192, 118.51), (16384, 121.02)):
        est = bench.compute_active_flops_per_token(cfg_48l, seq_len=seq_len, grad_ckpt=True)
        est_nockpt = bench.compute_active_flops_per_token(cfg_48l, seq_len=seq_len, grad_ckpt=False)
        assert est["num_hidden_layers"] == 48
        assert est["layer_type_counts"] == {"sliding_attention": 40, "full_attention": 8}
        assert est["vocab_size"] == 200058
        assert est["padded_vocab_size"] == 201024
        assert est["active_params_b"] == pytest.approx(18.8764, abs=0.01)
        assert est["effective_gflops_per_token"] == pytest.approx(expected_gf, rel=0.005)
        assert est["recompute_multiplier"] == pytest.approx(4.0 / 3.0, abs=1e-3)
        assert est_nockpt["hardware_flops_per_token"] == pytest.approx(est["effective_flops_per_token"], rel=1e-9)
        veomni_tflops = _estimate_inkling2_flops(SimpleNamespace(**cfg_48l["text_config"]), seq_len, [seq_len], 1.0)
        assert est["effective_gflops_per_token"] == pytest.approx(veomni_tflops * 1e3 / seq_len, rel=0.002)

    # 6L Tier-B (5 SWA + 1 Global) dynamic layer scaling matching roofline.md.
    for seq_len, expected_gf in ((4096, 24.34), (16384, 24.83)):
        est_6l = bench.compute_active_flops_per_token(cfg_6l, seq_len=seq_len, grad_ckpt=True)
        assert est_6l["num_hidden_layers"] == 6
        assert est_6l["layer_type_counts"] == {"sliding_attention": 5, "full_attention": 1}
        assert est_6l["active_params_b"] == pytest.approx(3.9767, abs=0.01)
        assert est_6l["effective_gflops_per_token"] == pytest.approx(expected_gf, rel=0.005)

    # Dry-run CLI: 8-GPU Tier-B 6L (auto profile + default EP=8 + invariant_veomni_fp8)
    parser = bench.build_parser()
    args_8g = parser.parse_args(
        [
            "--model",
            str(ckpt_6l),
            "--arm",
            "invariant_veomni_fp8",
            "--gpus",
            "0,1,2,3,4,5,6,7",
            "--suite",
            "quick",
            "--dry-run",
        ]
    )
    plan_8g = bench.build_benchmark_plan(args_8g)
    assert plan_8g["status"] == "dry_run_ok"
    assert plan_8g["config"]["model_profile"] == "inkling2"
    assert plan_8g["config"]["ep_sizes"] == [8]
    assert plan_8g["flops"]["active_params_b"] == pytest.approx(3.9767, abs=0.01)
    assert all(pt["use_remove_padding"] is True for pt in plan_8g["points"])

    # Dry-run CLI: 32-GPU 48L Full FSDP32 x EP8 with FSDP CPU offload
    args_32g = parser.parse_args(
        [
            "--model",
            str(ckpt_48l),
            "--model-profile",
            "inkling2",
            "--arm",
            "invariant_veomni_fp8",
            "--gpus",
            "0,1,2,3,4,5,6,7",
            "--nnodes",
            "4",
            "--fsdp-size",
            "32",
            "--ep-sizes",
            "8",
            "--seq-len",
            "8192",
            "--tokens-per-gpu",
            "65536",
            "--fsdp-cpu-offload",
            "--include-optimizer-step",
            "--dry-run",
        ]
    )
    plan_32g = bench.build_benchmark_plan(args_32g)
    assert plan_32g["status"] == "dry_run_ok"
    assert plan_32g["config"]["world_size"] == 32
    assert plan_32g["config"]["fsdp_cpu_offload"] is True
    assert plan_32g["flops"]["active_params_b"] == pytest.approx(18.8764, abs=0.01)
    assert plan_32g["flops"]["effective_gflops_per_token"] == pytest.approx(118.51, rel=0.005)


def test_bench_veomni_train_standalone_inkling2_buckets_batch_and_builder_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Inkling-2 profiler kernel buckets, synthetic SFT batch, and VeOmni builder wiring."""
    import importlib
    import json
    import sys
    import types

    from tools import bench_veomni_train_standalone as bench

    # 1. Profiler kernel buckets for every Inkling-2 kernel family.
    assert "Inkling2 Attn" in bench.GPU_KERNEL_BUCKETS
    assert "ShortConv/AttnRes" in bench.GPU_KERNEL_BUCKETS
    bucket_cases = {
        "_inkling2_attn_fwd_virtual_kernel": "Inkling2 Attn",
        "_inkling2_bwd_dq_drel_kernel": "Inkling2 Attn",
        "_inkling2_l2_clip_fwd_kernel": "Inkling2 Attn",
        "_inkling2_rel_logits_gemm_kernel": "Inkling2 Attn",
        "_inkling2_sconv_varlen_fwd_kernel": "ShortConv/AttnRes",
        "_inkling2_dynamic_sconv_bwd_stage1_kernel": "ShortConv/AttnRes",
        "_inkling2_attn_res_fwd_kernel": "ShortConv/AttnRes",
        "_inkling2_attn_res_bwd_stage2_kernel": "ShortConv/AttnRes",
        "_inkling2_route_from_logits_kernel": "MoE non-GEMM",
        "_inkling2_router_logits_triton_kernel": "MoE non-GEMM",
        "sm100_situ_moe_wcomb_k8": "MoE non-GEMM",
        "_ep_p2p_combine_k8_ep_tree_kernel": "EP P2P",
        "ep_all2all_dispatch_sm100": "EP P2P",
        "apply_sm100_fp32_softcap_kernel": "LM Head",
    }
    for kname, expected_bucket in bucket_cases.items():
        assert bench.classify_gpu_kernel_bucket(kname) == expected_bucket, kname

    # 2. Synthetic SFT batch construction for invariant_veomni_fp8 vs native_veomni.
    inv_batch, inv_key = bench._build_synthetic_sft_batch(
        tokens_per_gpu=64,
        seq_len=32,
        vocab_size=200058,
        model_profile="inkling2",
        arm="invariant_veomni_fp8",
        device=torch.device("cpu"),
        seed=42,
    )
    assert inv_key == "inkling2_scores"
    assert "_inkling2_scoring" in inv_batch
    assert tuple(inv_batch["_inkling2_scoring"].vocabulary_mask.shape) == (200058,)
    assert int(inv_batch["_inkling2_scoring"].chunk_size) == 2048

    nat_batch, nat_key = bench._build_synthetic_sft_batch(
        tokens_per_gpu=64,
        seq_len=32,
        vocab_size=200058,
        model_profile="inkling2",
        arm="native_veomni",
        device=torch.device("cpu"),
        seed=42,
    )
    assert nat_key == "loss"
    assert tuple(nat_batch["input_ids"].shape) == (2, 32)
    assert tuple(nat_batch["labels"].shape) == (2, 32)

    if importlib.util.find_spec("veomni") is None:
        return

    ops_inv = bench.build_inkling2_veomni_eager_ops_config()
    assert ops_inv.attn_implementation in ("eager", "veomni_eager")
    ops_nat, attn_nat = bench._build_native_veomni_ops_config("inkling2")
    assert attn_nat == "eager"
    assert ops_nat.attn_implementation in ("eager", "veomni_eager")

    # 3. Mock _build_veomni_model_and_optimizer wiring for MXFP8 EP=8 stream load.
    ckpt_dir = tmp_path / "Inkling-2-Small-MXFP8"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(_synthetic_inkling2_prod_config(num_hidden_layers=6)),
        encoding="utf-8",
    )
    (ckpt_dir / "hf_quant_config.json").write_text(
        json.dumps({"quant_method": "mxfp8"}), encoding="utf-8"
    )
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.llm.embed.weight": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )

    trace: dict[str, object] = {}

    class _DummyInkling2(torch.nn.Module):
        _no_split_modules = ["Inkling2DecoderLayer"]

        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                use_cache=True, text_config=types.SimpleNamespace(use_cache=True)
            )
            self.model = types.SimpleNamespace(
                language_model=types.SimpleNamespace(layers=[object()] * 6),
                vision_tower=torch.nn.Linear(4, 4, bias=False),
            )
            self.p_fp32 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.register_buffer("e_score_correction_bias", torch.ones(4, dtype=torch.float32))

    dummy = _DummyInkling2()

    import veomni.distributed.parallel_state as ps_mod
    import veomni.distributed.torch_parallelize as tp_mod
    import veomni.models.auto as auto_mod
    import invariant_kernel.integrations.transformers.inkling2.modeling as t_mod
    import invariant_kernel.integrations.veomni.compat as compat_mod
    import invariant_kernel.integrations.veomni.fast_stream_load as fsl_mod
    import invariant_kernel.integrations.veomni.inkling2 as v_ink_mod
    import invariant_kernel.integrations.veomni.inkling2_modeling as v_im_mod

    monkeypatch.setattr(compat_mod, "install_veomni_verl_compat", lambda: trace.setdefault("compat", True))
    monkeypatch.setattr(v_im_mod, "register_inkling2_veomni_modeling", lambda: trace.setdefault("registered", True))
    monkeypatch.setattr(ps_mod, "init_parallel_state", lambda **kw: trace.setdefault("ps_init", kw))
    monkeypatch.setattr(ps_mod, "get_parallel_state", lambda: types.SimpleNamespace(fsdp_enabled=True))
    monkeypatch.setattr(
        auto_mod,
        "build_foundation_model",
        lambda **kw: (trace.setdefault("build_kw", kw), dummy)[1],
    )
    monkeypatch.setattr(t_mod, "ensure_meta_inkling2_fp32_params", lambda m: trace.setdefault("meta_fp32", m is dummy))
    monkeypatch.setattr(t_mod, "inkling2_fp32_parameters", lambda m: (trace.setdefault("fp32_params", True), [dummy.p_fp32])[1])
    monkeypatch.setattr(
        v_im_mod,
        "freeze_inkling2_vision_tower",
        lambda m: (trace.setdefault("vit_frozen", True), {"frozen_vision_tower_parameters": 16})[1],
    )
    monkeypatch.setattr(
        v_ink_mod,
        "install_inkling2_veomni_forward",
        lambda m, **kw: trace.setdefault("install_fwd", kw),
    )
    monkeypatch.setattr(
        fsl_mod,
        "install_veomni_fast_ep_stream_load",
        lambda: trace.setdefault("fast_ep_stream", True),
    )
    monkeypatch.setattr(
        tp_mod,
        "build_parallelize_model",
        lambda m, **kw: (trace.setdefault("parallelize_kw", kw), m)[1],
    )

    cfg = bench.validate_args(
        bench.build_parser().parse_args(
            [
                "--model",
                str(ckpt_dir),
                "--arm",
                "invariant_veomni_fp8",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--ep-sizes",
                "8",
                "--no-include-optimizer-step",
                "--dry-run",
            ]
        )
    )
    mod, opt = bench._build_veomni_model_and_optimizer(cfg, arm="invariant_veomni_fp8", ep_size=8)
    assert mod is dummy and opt is None
    assert trace["registered"] is True
    assert trace["meta_fp32"] is True
    assert trace["vit_frozen"] is True
    assert trace["fp32_params"] is True
    assert trace["fast_ep_stream"] is True
    assert trace["build_kw"]["attn_implementation"] == "eager"
    assert trace["install_fwd"] == {"strict": False, "fp8_w8a8": True}
    assert trace["parallelize_kw"]["extra_parallel_stream_load"] is True
    assert trace["parallelize_kw"]["broadcast_model_weights_from_rank0"] is False
    assert trace["parallelize_kw"]["should_skip_hf_weight_load"] is False

    # Verify --random-weights disables extra_parallel_stream_load and zeros e_score_correction_bias in FP32.
    trace.clear()
    cfg_rand = dict(cfg, random_weights=True)
    bench._build_veomni_model_and_optimizer(cfg_rand, arm="invariant_veomni_fp8", ep_size=8)
    assert "fast_ep_stream" not in trace
    assert "extra_parallel_stream_load" not in trace["parallelize_kw"]
    assert trace["parallelize_kw"]["should_skip_hf_weight_load"] is True
    assert torch.equal(dummy.e_score_correction_bias, torch.zeros(4, dtype=torch.float32))
    assert sys.modules  # keep lint clean


@pytest.mark.skipif(not _has_inkling2_hf(), reason=_SKIP_NO_INKLING2_HF)
def test_inkling2_fsdp2_fp32_leaves_and_projections_invoke_forward_pre_hooks() -> None:
    """Anti-regression (8-GPU FSDP2 P0): every FSDP2 FP32 leaf & linear fires forward_pre_hook.

    VeOmni ``native_fp32_param_groups`` + ``get_ignore_modules_in_mixed_precision()``
    wraps ``Inkling2ShortConvolution``, ``Inkling2BlockAttentionResidual``, and
    ``Inkling2TopKRouter`` as independent ``FSDPModule`` leaves alongside
    ``Inkling2Experts``. Bypassing ``mod(...)`` leaves ``Shard(0)`` parameters
    sharded (1/8 rows on FSDP=8) and triggers a Triton IMA on GPU.
    """
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2BlockAttentionResidual,
        Inkling2DynamicShortConvolution,
        Inkling2Experts,
        Inkling2ForConditionalGeneration,
        Inkling2ShortConvolution,
        Inkling2TopKRouter,
    )

    torch.manual_seed(147)
    cfg = Inkling2Config(
        text_config={
            "vocab_size": 256,
            "unpadded_vocab_size": 240,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_layers_per_attn_res_block": 6,
            "layer_types": [
                "hybrid_sliding",
                "hybrid_sliding",
                "hybrid_sliding",
                "hybrid_sliding",
                "hybrid_sliding",
                "hybrid",
            ],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 16,
            "sliding_window_size": 8,
            "rel_extent": 8,
            "d_rel": 16,
            "n_routed_experts": 16,
            "num_local_experts": 16,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 32,
            "intermediate_size": 32,
            "final_logit_softcapping": 30.0,
            "log_scaling_n_floor": 8,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "posemb_grid_size": 4,
            "projection_hidden_dim": 64,
            "text_hidden_size": 64,
        },
        image_token_id=200,
    )
    model = Inkling2ForConditionalGeneration(cfg).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_inkling2_fp32_param_name(name):
                param.data = param.data.to(torch.float32)
        for name, buf in model.named_buffers():
            if is_inkling2_fp32_buffer_name(name):
                buf.data = buf.data.to(torch.float32)

    census = install_inkling2_veomni_forward(model, strict=False, fp8_w8a8=False)
    assert census["sconv_modules"] == 24
    assert census["attn_res_queries"] == 12

    # 1. Verify EVERY FSDP2 FP32 leaf, dynamic sconv, experts, and linear/norm projection fires pre-hook.
    name_to_mod = dict(model.named_modules())
    fp32_fsdp_leaf_names: set[str] = set()
    for param_name, _ in model.named_parameters():
        if not is_inkling2_fp32_param_name(param_name):
            continue
        owner_name = param_name.rsplit(".", 1)[0]
        # Static ShortConv wraps Conv1d; VeOmni FSDP2 wraps Inkling2ShortConvolution (parent of conv1d).
        if owner_name.endswith(".conv1d"):
            owner_name = owner_name.rsplit(".", 1)[0]
        assert isinstance(
            name_to_mod[owner_name],
            (Inkling2ShortConvolution, Inkling2BlockAttentionResidual, Inkling2TopKRouter),
        ), f"Unexpected FP32 owner class for {param_name}: {owner_name}"
        fp32_fsdp_leaf_names.add(owner_name)

    # 6L (5 local + 1 full): 22 static sconv + 12 attn_res + 6 router = 40 FP32 FSDP2 leaves.
    assert len(fp32_fsdp_leaf_names) == 40

    tracked_modules: dict[str, torch.nn.Module] = {}
    for name, mod in name_to_mod.items():
        if "vision_tower" in name:
            continue
        if name in fp32_fsdp_leaf_names:
            tracked_modules[name] = mod
        elif isinstance(mod, (Inkling2DynamicShortConvolution, Inkling2Experts)):
            tracked_modules[name] = mod
        elif isinstance(mod, torch.nn.Linear) and not name.endswith(".sconv.weight_proj"):
            tracked_modules[name] = mod
        elif name in (
            "model.language_model.embed_tokens",
            "model.language_model.embed_tokens.embed_norm",
            "model.language_model.layers.0.input_layernorm",
        ):
            tracked_modules[name] = mod

    pre_hook_counts: dict[str, int] = {name: 0 for name in tracked_modules}
    handles = []
    for name, mod in tracked_modules.items():
        def _record(_m, _inp, _name=name):
            pre_hook_counts[_name] += 1

        handles.append(mod.register_forward_pre_hook(_record))

    input_ids = torch.randint(0, 180, (2, 10), dtype=torch.long)
    attention_mask = torch.ones((2, 10), dtype=torch.long)
    attention_mask[1, 7:] = 0

    model.eval()
    with torch.no_grad():
        logits_ref = model(input_ids=input_ids, attention_mask=attention_mask).logits.clone()

    for h in handles:
        h.remove()

    never_fired = sorted(name for name, count in pre_hook_counts.items() if count == 0)
    assert not never_fired, f"Bypassed submodules (FSDP2 pre-hook never fired): {never_fired}"

    # 2. Simulated 8-GPU FSDP2 Shard(0) unshard/reshard test on EVERY FP32 leaf + experts!
    #    Outside mod(...), each leaf holds only a 1/8-row shard. If any code bypasses mod(...),
    #    forward immediately fails with a shape mismatch (mirroring the 8-GPU Triton IMA).
    full_backups: dict[str, list[tuple[torch.nn.Parameter, torch.Tensor]]] = {}
    sim_handles = []
    sim_pre_counts: dict[str, int] = {}
    sim_post_counts: dict[str, int] = {}

    fsdp_leaf_names = sorted(
        fp32_fsdp_leaf_names
        | {n for n, m in name_to_mod.items() if isinstance(m, Inkling2Experts)}
    )
    for name in fsdp_leaf_names:
        mod = name_to_mod[name]
        sim_pre_counts[name] = 0
        sim_post_counts[name] = 0
        entries: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        for p in mod.parameters():
            full_data = p.data.clone()
            entries.append((p, full_data))
            shard_rows = max(1, int(full_data.shape[0]) // 8)
            p.data = full_data[:shard_rows].clone()
        full_backups[name] = entries

        def _unshard(_m, _inp, _name=name):
            sim_pre_counts[_name] += 1
            for p, full_data in full_backups[_name]:
                p.data = full_data

        def _reshard(_m, _inp, _out, _name=name):
            sim_post_counts[_name] += 1
            for p, full_data in full_backups[_name]:
                shard_rows = max(1, int(full_data.shape[0]) // 8)
                p.data = full_data[:shard_rows].clone()

        sim_handles.append(mod.register_forward_pre_hook(_unshard))
        sim_handles.append(mod.register_forward_hook(_reshard))

    try:
        with torch.no_grad():
            logits_sim = model(input_ids=input_ids, attention_mask=attention_mask).logits
        assert torch.equal(logits_ref, logits_sim)
        assert all(sim_pre_counts[n] == 1 and sim_post_counts[n] == 1 for n in fsdp_leaf_names)
    finally:
        for h in sim_handles:
            h.remove()
        for entries in full_backups.values():
            for p, full_data in entries:
                p.data = full_data

    # 3. Verify gradient checkpointing (use_reentrant=False) fires layer FP32 leaves in fwd + recompute.
    ckpt_counts: dict[str, int] = {name: 0 for name in fp32_fsdp_leaf_names}
    ckpt_handles = [
        name_to_mod[n].register_forward_pre_hook(
            lambda _m, _inp, _n=n: ckpt_counts.__setitem__(_n, ckpt_counts[_n] + 1)
        )
        for n in fp32_fsdp_leaf_names
    ]
    try:
        model.zero_grad(set_to_none=True)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        out_ckpt = model(input_ids=input_ids, attention_mask=attention_mask)
        assert torch.equal(logits_ref, out_ckpt.logits.detach())
        out_ckpt.logits[:, :7, :].sum().backward()
    finally:
        for h in ckpt_handles:
            h.remove()

    for name in fp32_fsdp_leaf_names:
        expected_calls = 1 if name.endswith(".final_input") else 2
        assert ckpt_counts[name] == expected_calls, (
            f"Expected {expected_calls} pre-hook calls for {name} under grad_ckpt, got {ckpt_counts[name]}"
        )
    for name, param in model.named_parameters():
        if is_inkling2_fp32_param_name(name):
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"


@pytest.mark.skipif(not _has_inkling2_hf(), reason=_SKIP_NO_INKLING2_HF)
def test_inkling2_vision_forward_unshards_and_reshards_fsdp2_vision_layers(monkeypatch):
    """Anti-regression for Review #7 P1-1: _inkling2_vision_forward unshards/reshards FSDP2 ViT layers."""
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2ForConditionalGeneration,
    )

    from invariant_kernel.integrations.transformers.inkling2 import modeling as hf_mod

    torch.manual_seed(17)
    cfg = Inkling2Config(
        text_config={
            "vocab_size": 256,
            "unpadded_vocab_size": 240,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_layers_per_attn_res_block": 6,
            "local_layer_ids": [0, 1, 2, 3, 4],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 16,
            "sliding_window_size": 8,
            "rel_extent": 8,
            "d_rel": 4,
            "n_routed_experts": 16,
            "num_local_experts": 16,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 32,
            "intermediate_size": 32,
            "final_logit_softcapping": 30.0,
            "log_scaling_n_floor": 8,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "posemb_grid_size": 4,
            "projection_hidden_dim": 64,
            "text_hidden_size": 64,
        },
        image_token_id=200,
    )
    model = Inkling2ForConditionalGeneration(cfg).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_inkling2_fp32_param_name(name):
                param.data = param.data.to(torch.float32)
        for name, buf in model.named_buffers():
            if is_inkling2_fp32_buffer_name(name):
                buf.data = buf.data.to(torch.float32)

    census = install_inkling2_veomni_forward(
        model,
        strict=False,
        fp8_w8a8=False,
        tp_tree_leaves=2,
        ep_tree_leaves=2,
    )
    assert census["sconv_modules"] == 24

    mm_ids = torch.randint(0, 180, (1, 12), dtype=torch.long)
    mm_ids[0, 2:6] = 200
    grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)
    pixel_values = torch.randn(4, 8, 8, 3, dtype=torch.bfloat16)

    model.eval()
    with torch.no_grad():
        ref_logits = model(
            input_ids=mm_ids,
            pixel_values=pixel_values,
            image_grid_thw=grid_thw,
        ).logits.clone()

    # Simulate FSDP2 Shard(0) wrapping on every vision_tower.layers[*] with async unshard/reshard.
    vit = model.model.vision_tower
    backups: dict[int, list[tuple[torch.nn.Parameter, torch.Tensor]]] = {}
    counts: dict[int, dict[str, int]] = {}

    class _FakeUnshardHandle:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def wait(self) -> None:
            counts[self._idx]["wait"] += 1
            for p, full_data in backups[self._idx]:
                p.data = full_data

    def _shard_layer(idx: int) -> None:
        for p, full_data in backups[idx]:
            shard_rows = max(1, int(full_data.shape[0]) // 8)
            p.data = full_data[:shard_rows].clone()

    for idx, layer in enumerate(vit.layers):
        counts[idx] = {"unshard": 0, "wait": 0, "reshard": 0}
        backups[idx] = [(p, p.data.clone()) for p in layer.parameters()]
        _shard_layer(idx)

        def _unshard(async_op: bool = False, _idx: int = idx):
            counts[_idx]["unshard"] += 1
            handle = _FakeUnshardHandle(_idx)
            if async_op:
                return handle
            handle.wait()
            return None

        def _reshard(_idx: int = idx) -> None:
            counts[_idx]["reshard"] += 1
            _shard_layer(_idx)

        layer.unshard = _unshard  # type: ignore[attr-defined]
        layer.reshard = _reshard  # type: ignore[attr-defined]

    try:
        with torch.no_grad():
            sharded_logits = model(
                input_ids=mm_ids,
                pixel_values=pixel_values,
                image_grid_thw=grid_thw,
            ).logits
        assert torch.equal(ref_logits, sharded_logits)
        for idx, layer in enumerate(vit.layers):
            assert counts[idx] == {"unshard": 1, "wait": 1, "reshard": 1}
            for p, full_data in backups[idx]:
                assert p.shape[0] == max(1, int(full_data.shape[0]) // 8)

        # Verify reshard runs in finally even when the ViT kernel raises.
        def _boom(*_args, **_kwargs):
            raise RuntimeError("injected_vit_failure")

        monkeypatch.setattr(hf_mod, "inkling2_vit_forward_from_hf_module", _boom)
        with pytest.raises(RuntimeError, match="injected_vit_failure"):
            vit(pixel_values, grid_thw)
        for idx, layer in enumerate(vit.layers):
            assert counts[idx] == {"unshard": 2, "wait": 2, "reshard": 2}
            for p, full_data in backups[idx]:
                assert p.shape[0] == max(1, int(full_data.shape[0]) // 8)
    finally:
        for idx, layer in enumerate(vit.layers):
            if hasattr(layer, "unshard"):
                delattr(layer, "unshard")
            if hasattr(layer, "reshard"):
                delattr(layer, "reshard")
            for p, full_data in backups[idx]:
                p.data = full_data


def test_inkling2_ensure_fsdp_non_view_zero_copy_and_hook_safety():
    """Anti-regression for Stage 3A-Opt3: _ensure_fsdp_non_view clears _base with zero copy."""
    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        _ensure_fsdp_non_view,
    )

    x = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: _ensure_fsdp_non_view(a[0]), (x,))

    # Contiguous view preserves exact storage pointer (0 extra allocation / 0 copy)
    base = torch.randn(4, 8, requires_grad=True)
    y = (base * 3.0).view(1, 4, 8)
    assert y._base is not None
    z = _ensure_fsdp_non_view(y)
    assert z._base is None
    assert z.data_ptr() == y.data_ptr()
    assert torch.equal(z, y)

    # Pre-backward hook survives an in-place op on the non-view output
    hook_fired: list[float] = []
    z.register_hook(lambda g: hook_fired.append(float(g.sum())))
    z.add_(1.0)
    z.sum().backward()
    assert hook_fired == [32.0]
    assert torch.allclose(base.grad, torch.full_like(base, 3.0))

    # Non-contiguous view materializes contiguous non-view cleanly
    nc_base = torch.randn(4, 8, requires_grad=True)
    nc_view = (nc_base * 2.0).transpose(0, 1)
    assert not nc_view.is_contiguous() and nc_view._base is not None
    nc_out = _ensure_fsdp_non_view(nc_view)
    assert nc_out._base is None and nc_out.is_contiguous()
    assert torch.equal(nc_out, nc_view)
    nc_out.sum().backward()
    assert torch.allclose(nc_base.grad, torch.full_like(nc_base, 2.0))

    # No-grad / non-view fast path is identity
    with torch.no_grad():
        no_grad_v = torch.randn(4, 8).view(1, 4, 8)
        assert _ensure_fsdp_non_view(no_grad_v) is no_grad_v


@pytest.mark.skipif(not _has_inkling2_hf(), reason=_SKIP_NO_INKLING2_HF)
def test_inkling2_fsdp2_cpu_offload_fwdpipe_zero_view_warnings_and_0ulp_parity():
    """Verify FSDP2 CPUOffloadPolicy + forward-pipelined CPU AdamW + 0 view warnings on 6L Inkling-2."""
    import os
    import socket
    import warnings

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config

    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        ensure_meta_inkling2_fp32_params,
        inkling2_fp32_parameters,
    )
    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
        _get_fsdp_forward_tracker,
        configure_cpu_offload_adamw,
        drain_forward_pipelined_cpu_adamw,
        install_fsdp2_cpu_offload_opt,
    )
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        freeze_inkling2_vision_tower,
        register_inkling2_veomni_modeling,
        resolve_veomni_inkling2_model_class,
    )
    from invariant_kernel.integrations.verl._common import native_fp32_param_groups

    class _DuckMultiOptimizer:
        def __init__(self, optimizers_dict: dict[str, torch.optim.Optimizer]) -> None:
            self.optimizers_dict = optimizers_dict

        def step(self) -> None:
            for opt in self.optimizers_dict.values():
                opt.step()

        def zero_grad(self, set_to_none: bool = True) -> None:
            for opt in self.optimizers_dict.values():
                opt.zero_grad(set_to_none=set_to_none)

    def _build_wrapped_6l_model(seed: int):
        torch.manual_seed(seed)
        cfg = Inkling2Config(
            text_config={
                "vocab_size": 256,
                "unpadded_vocab_size": 240,
                "hidden_size": 64,
                "num_hidden_layers": 6,
                "n_layers_per_attn_res_block": 6,
                "local_layer_ids": [0, 1, 2, 3, 4],
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 2,
                "swa_head_dim": 16,
                "sliding_window_size": 8,
                "rel_extent": 8,
                "d_rel": 4,
                "n_routed_experts": 16,
                "num_local_experts": 16,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 32,
                "intermediate_size": 32,
                "final_logit_softcapping": 30.0,
                "log_scaling_n_floor": 8,
            },
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "patch_size": 4,
                "spatial_merge_size": 2,
                "posemb_grid_size": 4,
                "projection_hidden_dim": 64,
                "text_hidden_size": 64,
            },
            image_token_id=200,
        )
        cls = resolve_veomni_inkling2_model_class("Inkling2ForConditionalGeneration")
        model = cls._from_config(cfg).float()
        ensure_meta_inkling2_fp32_params(model)
        freeze_inkling2_vision_tower(model)
        install_inkling2_veomni_forward(model, strict=False, fp8_w8a8=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        mesh = init_device_mesh("cpu", (1,))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=True,
        )
        offload_policy = CPUOffloadPolicy(pin_memory=False)
        a_logs = inkling2_fp32_parameters(model)
        mp_ignored = model.get_ignore_modules_in_mixed_precision()

        with native_fp32_param_groups(a_logs):
            for layer in model.model.language_model.layers:
                fully_shard(
                    layer.mlp.experts,
                    mesh=mesh,
                    mp_policy=mp_policy,
                    offload_policy=offload_policy,
                    reshard_after_forward=True,
                )
                for sub in layer.modules():
                    if isinstance(sub, mp_ignored) and sub is not layer:
                        fully_shard(
                            sub,
                            mesh=mesh,
                            offload_policy=offload_policy,
                            reshard_after_forward=False,
                        )
                fully_shard(
                    layer,
                    mesh=mesh,
                    mp_policy=mp_policy,
                    offload_policy=offload_policy,
                    reshard_after_forward=True,
                )
            for vlayer in model.model.vision_tower.layers:
                fully_shard(
                    vlayer,
                    mesh=mesh,
                    mp_policy=mp_policy,
                    offload_policy=offload_policy,
                    reshard_after_forward=True,
                )
            fully_shard(model, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)
        return model

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    prev_addr = os.environ.get("MASTER_ADDR")
    prev_port = os.environ.get("MASTER_PORT")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    created_pg = False
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        created_pg = True

    try:
        register_inkling2_veomni_modeling()
        install_fsdp2_cpu_offload_opt()

        model_pipe = _build_wrapped_6l_model(seed=101)
        model_sync = _build_wrapped_6l_model(seed=101)

        ep_pipe = [p for n, p in model_pipe.named_parameters() if p.requires_grad and ".experts." in n]
        dense_pipe = [p for n, p in model_pipe.named_parameters() if p.requires_grad and ".experts." not in n]
        assert len(ep_pipe) == 12 and len(dense_pipe) == 122

        multi_pipe = _DuckMultiOptimizer(
            {
                "ep": torch.optim.AdamW(ep_pipe, lr=1e-4, foreach=True, fused=False),
                "non_extra_parallel": torch.optim.AdamW(dense_pipe, lr=1e-4, foreach=True, fused=False),
            }
        )
        summary = configure_cpu_offload_adamw(multi_pipe, forward_pipelined_step=True)
        assert summary["fused_enabled"] == 2
        assert summary["foreach_disabled"] == 2
        assert summary["fallback_single_tensor"] == 0
        assert summary["forward_pipelined_leaves"] == 2

        ep_sync = [p for n, p in model_sync.named_parameters() if p.requires_grad and ".experts." in n]
        dense_sync = [p for n, p in model_sync.named_parameters() if p.requires_grad and ".experts." not in n]
        multi_sync = _DuckMultiOptimizer(
            {
                "ep": torch.optim.AdamW(ep_sync, lr=1e-4, foreach=True, fused=False),
                "non_extra_parallel": torch.optim.AdamW(dense_sync, lr=1e-4, foreach=True, fused=False),
            }
        )
        configure_cpu_offload_adamw(multi_sync, forward_pipelined_step=False)

        torch.manual_seed(77)
        input_ids = torch.randint(0, 180, (1, 16), dtype=torch.long)
        position_ids = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0)
        labels = input_ids.clone()

        # Step 1: verify ZERO FSDP2 view-tensor warnings across all wrapped Inkling-2 modules!
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_pipe_1 = model_pipe(input_ids=input_ids, position_ids=position_ids, labels=labels)
            out_pipe_1.loss.backward()
        view_warnings = [
            str(w.message) for w in caught if "returned a view tensor" in str(w.message)
        ]
        assert not view_warnings, f"Unexpected FSDP2 view-tensor warnings: {view_warnings[:3]}"

        # Every trainable param (134/134) must be tracked in Forward Execution Order.
        tracker = _get_fsdp_forward_tracker()
        all_trainable_pipe = ep_pipe + dense_pipe
        assert all(p.grad is not None and tracker.get_param_group(p) is not None for p in all_trainable_pipe)

        multi_pipe.step()
        multi_pipe.zero_grad(set_to_none=True)
        ex = multi_pipe._cpu_offload_fwd_pipelined_executor
        assert ex._enqueued_units == 53

        out_sync_1 = model_sync(input_ids=input_ids, position_ids=position_ids, labels=labels)
        out_sync_1.loss.backward()
        multi_sync.step()
        multi_sync.zero_grad(set_to_none=True)
        assert torch.equal(out_pipe_1.loss.detach(), out_sync_1.loss.detach())

        # Step 2: overlaps Step 1 CPU AdamW with Step 2 forward; must match sync baseline at 0-ULP!
        with warnings.catch_warnings(record=True) as caught2:
            warnings.simplefilter("always")
            out_pipe_2 = model_pipe(input_ids=input_ids, position_ids=position_ids, labels=labels)
            out_pipe_2.loss.backward()
        view_warnings2 = [
            str(w.message) for w in caught2 if "returned a view tensor" in str(w.message)
        ]
        assert not view_warnings2
        multi_pipe.step()
        multi_pipe.zero_grad(set_to_none=True)
        drain_forward_pipelined_cpu_adamw(multi_pipe)
        assert ex._enqueued_units == 106 and ex._completed_units == 106

        out_sync_2 = model_sync(input_ids=input_ids, position_ids=position_ids, labels=labels)
        out_sync_2.loss.backward()
        multi_sync.step()
        multi_sync.zero_grad(set_to_none=True)

        assert torch.equal(out_pipe_2.loss.detach(), out_sync_2.loss.detach())
        for (n1, p1), (n2, p2) in zip(
            model_pipe.named_parameters(), model_sync.named_parameters()
        ):
            assert n1 == n2
            t1 = p1.to_local() if hasattr(p1, "to_local") else p1
            t2 = p2.to_local() if hasattr(p2, "to_local") else p2
            assert torch.equal(t1, t2), f"0-ULP mismatch after 2 fwdpipe steps on {n1}"
    finally:
        drain_forward_pipelined_cpu_adamw()
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()
        if prev_addr is None:
            os.environ.pop("MASTER_ADDR", None)
        else:
            os.environ["MASTER_ADDR"] = prev_addr
        if prev_port is None:
            os.environ.pop("MASTER_PORT", None)
        else:
            os.environ["MASTER_PORT"] = prev_port


def test_inkling2_bench_fsdp_cpu_offload_wiring_and_profiler_buckets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify bench_veomni_train_standalone Inkling-2 --fsdp-cpu-offload (8G/32G) & CuTe Attn buckets."""
    import importlib.util
    import json
    import sys
    import types

    bench_path = REPO_ROOT / "tools" / "bench_veomni_train_standalone.py"
    spec = importlib.util.spec_from_file_location("_test_bench_veomni_inkling2", bench_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    sys.modules["_test_bench_veomni_inkling2"] = bench
    try:
        spec.loader.exec_module(bench)

        # 1. Profiler kernel bucketing: CuTe SM100 + Triton Inkling-2 Attn kernels -> "Inkling2 Attn"
        attn_kernels = (
            "kernel_cutlass_kernel_invariant_kernelkernelsinkling2attention_cute_sm100"
            "Inkling2PrefillSm100_object_at__tensor000_o_128111012_tensor000_o_128111012_tensor000",
            "kernel_cutlass_kernel_invariant_kernelkernelsinkling2attention_cute_sm100Inkling2DecodeSm100",
            "kernel_cutlass_kernel_invariant_kernelkernelsinkling2attention_cute_sm100Inkling2OrderedMergeSm100",
            "kernel_cutlass_kernel_invariant_kernelkernelsinkling2attention_bwd_cute_sm100Inkling2BwdSm100",
            "inkling2_prefill_sm100_fwd",
            "inkling2_decode_sm100_fwd",
            "inkling2_ordered_merge_sm100",
            "inkling2_bwd_dq_drel_kernel",
            "_inkling2_bwd_dkv_kernel",
            "_inkling2_bwd_preprocess_gate_sink_kernel",
            "_inkling2_rel_logits_gemm_kernel",
            "Inkling2PrefillSm100",
            "Inkling2DecodeSm100",
            "Inkling2OrderedMergeSm100",
        )
        for name in attn_kernels:
            assert bench.classify_gpu_kernel_bucket(name) == "Inkling2 Attn", name

        # Non-attention Inkling-2 buckets must remain strictly disjoint
        assert bench.classify_gpu_kernel_bucket("_inkling2_attn_res_bwd_stage1_kernel") == "ShortConv/AttnRes"
        assert bench.classify_gpu_kernel_bucket("_inkling2_static_sconv_bwd_stage1_kernel") == "ShortConv/AttnRes"
        assert bench.classify_gpu_kernel_bucket("_inkling2_dynamic_sconv_bwd_stage1_kernel") == "ShortConv/AttnRes"
        assert bench.classify_gpu_kernel_bucket("_inkling2_route_bwd_scatter_kernel") == "MoE non-GEMM"
        assert bench.classify_gpu_kernel_bucket("_inkling2_router_logits_triton_kernel") == "MoE non-GEMM"
        assert (
            bench.classify_gpu_kernel_bucket(
                "kernel_cutlass_kernel_quackepiloguefrontendGemmMod__epi_dsitu_full"
            )
            == "GEMM"
        )

        # 2. CLI validation & dry-run plan for 8-GPU Tier-B 6L and 32-GPU 48L with --fsdp-cpu-offload
        ckpt = tmp_path / "Inkling-2-Small-MXFP8"
        ckpt.mkdir()
        (ckpt / "hf_quant_config.json").write_text('{"quant_algo": "MXFP8"}', encoding="utf-8")
        (ckpt / "config.json").write_text(
            json.dumps(
                {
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
                }
            ),
            encoding="utf-8",
        )

        # Mutual exclusion with SwapAdamW (--optimizer-state-offload cpu)
        with pytest.raises(ValueError, match="mutually exclusive"):
            bench.validate_args(
                bench.build_parser().parse_args(
                    [
                        "--model",
                        str(ckpt),
                        "--model-profile",
                        "inkling2",
                        "--arm",
                        "invariant_veomni_fp8",
                        "--gpus",
                        "0,1,2,3,4,5,6,7",
                        "--fsdp-cpu-offload",
                        "--include-optimizer-step",
                        "--optimizer-state-offload",
                        "cpu",
                        "--dry-run",
                    ]
                )
            )

        # 8-GPU Tier-B (T_mb=32768) & 32-GPU 48L (T_mb=65536) plans
        for nnodes, fsdp_size, tpg in ((1, 8, 32768), (4, 32, 65536)):
            args = bench.build_parser().parse_args(
                [
                    "--model",
                    str(ckpt),
                    "--model-profile",
                    "inkling2",
                    "--arm",
                    "invariant_veomni_fp8",
                    "--gpus",
                    "0,1,2,3,4,5,6,7",
                    "--nnodes",
                    str(nnodes),
                    "--ep-sizes",
                    "8",
                    "--fsdp-size",
                    str(fsdp_size),
                    "--seq-len",
                    "4096",
                    "--tokens-per-gpu",
                    str(tpg),
                    "--fsdp-cpu-offload",
                    "--include-optimizer-step",
                    "--dry-run",
                ]
            )
            cfg = bench.validate_args(args)
            assert cfg["fsdp_cpu_offload"] is True
            assert cfg["use_swap_adamw"] is False
            assert cfg["world_size"] == 8 * nnodes
            assert cfg["fsdp_size"] == fsdp_size
            plan = bench.build_benchmark_plan(args)
            assert "fsdp_cpu_offload=True" in plan["markdown"]
            assert "FSDP2-CPU-AdamW" in plan["markdown"]

        # Without offload + --include-optimizer-step, markdown warns to enable --fsdp-cpu-offload
        no_offload_args = bench.build_parser().parse_args(
            [
                "--model",
                str(ckpt),
                "--model-profile",
                "inkling2",
                "--arm",
                "invariant_veomni_fp8",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--include-optimizer-step",
                "--optimizer-state-offload",
                "none",
                "--dry-run",
            ]
        )
        no_offload_plan = bench.build_benchmark_plan(no_offload_args)
        assert "--fsdp-cpu-offload" in no_offload_plan["markdown"]

        # 3. Verify _build_veomni_model_and_optimizer wires FSDP2 CPU offload + fwdpipe for inkling2
        trace: dict[str, object] = {}

        class _DummyInkling2:
            _no_split_modules = ["Inkling2SlidingDecoderLayer", "Inkling2FullDecoderLayer"]
            layers: tuple[object, ...] = ()
            config = types.SimpleNamespace(use_cache=True, text_config=types.SimpleNamespace(use_cache=True))

            def train(self) -> None:
                trace["train_called"] = True

            def named_modules(self):
                return []

        dummy = _DummyInkling2()
        fake_opt = object()
        fake_fp32_param = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))

        fake_veomni_args = types.ModuleType("veomni.arguments")

        class _MixedPrecisionConfig:
            def __init__(self, **kw):
                self.enable = kw.get("enable", True)
                self.kw = kw

        class _OptimizerConfig:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        fake_veomni_args.MixedPrecisionConfig = _MixedPrecisionConfig  # type: ignore[attr-defined]
        fake_veomni_args.OptimizerConfig = _OptimizerConfig  # type: ignore[attr-defined]

        fake_ps = types.ModuleType("veomni.distributed.parallel_state")
        fake_ps.init_parallel_state = lambda **kw: trace.setdefault("parallel_state", kw)  # type: ignore[attr-defined]
        fake_ps.get_parallel_state = lambda: types.SimpleNamespace(fsdp_enabled=True)  # type: ignore[attr-defined]

        fake_tp = types.ModuleType("veomni.distributed.torch_parallelize")

        def _fake_parallelize(mod, **kw):
            trace["parallelize_kwargs"] = kw
            return mod

        fake_tp.build_parallelize_model = _fake_parallelize  # type: ignore[attr-defined]
        fake_tp.parallelize_model_fsdp2 = _fake_parallelize  # type: ignore[attr-defined]

        fake_auto = types.ModuleType("veomni.models.auto")
        fake_auto.build_foundation_model = lambda **kw: dummy  # type: ignore[attr-defined]

        fake_opt_mod = types.ModuleType("veomni.optim.optimizer")

        def _fake_build_opt(mod, **kw):
            trace["opt_kwargs"] = kw
            return fake_opt

        fake_opt_mod.build_optimizer = _fake_build_opt  # type: ignore[attr-defined]

        for mod_name, mod_obj in (
            ("veomni", types.ModuleType("veomni")),
            ("veomni.arguments", fake_veomni_args),
            ("veomni.distributed", types.ModuleType("veomni.distributed")),
            ("veomni.distributed.parallel_state", fake_ps),
            ("veomni.distributed.torch_parallelize", fake_tp),
            ("veomni.models", types.ModuleType("veomni.models")),
            ("veomni.models.auto", fake_auto),
            ("veomni.optim", types.ModuleType("veomni.optim")),
            ("veomni.optim.optimizer", fake_opt_mod),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        sys.modules["veomni.distributed"].parallel_state = fake_ps  # type: ignore[attr-defined]

        import invariant_kernel.integrations.transformers.inkling2.modeling as inkling2_hf_mod
        import invariant_kernel.integrations.veomni._common as veomni_common
        import invariant_kernel.integrations.veomni.compat as veomni_compat
        import invariant_kernel.integrations.veomni.fast_stream_load as fast_stream_load
        import invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt as cpu_offload_opt
        import invariant_kernel.integrations.veomni.inkling2 as veomni_inkling2
        import invariant_kernel.integrations.veomni.inkling2_modeling as veomni_inkling2_modeling
        import invariant_kernel.integrations.verl._common as verl_common
        from contextlib import contextmanager

        @contextmanager
        def _fake_native_fp32(params):
            trace["native_fp32_params"] = list(params)
            yield

        monkeypatch.setattr(veomni_compat, "install_veomni_verl_compat", lambda: None)
        monkeypatch.setattr(veomni_inkling2_modeling, "register_inkling2_veomni_modeling", lambda: {})
        monkeypatch.setattr(veomni_inkling2, "build_inkling2_veomni_eager_ops_config", lambda: "EAGER")
        monkeypatch.setattr(veomni_inkling2, "install_inkling2_veomni_forward", lambda *a, **kw: {})
        monkeypatch.setattr(inkling2_hf_mod, "ensure_meta_inkling2_fp32_params", lambda mod: None)
        monkeypatch.setattr(inkling2_hf_mod, "inkling2_fp32_parameters", lambda mod: [fake_fp32_param])
        monkeypatch.setattr(verl_common, "native_fp32_param_groups", _fake_native_fp32)
        monkeypatch.setattr(veomni_common, "text_model", lambda mod: mod)
        monkeypatch.setattr(bench, "_freeze_non_text_modules_symmetrically", lambda mod, **kw: None)
        monkeypatch.setattr(bench, "_load_safetensors_index", lambda path: {"w": 0})
        monkeypatch.setattr(
            cpu_offload_opt,
            "install_fsdp2_cpu_offload_opt",
            lambda: trace.__setitem__("cpu_offload_opt_installed", True) or {},
        )
        monkeypatch.setattr(
            cpu_offload_opt,
            "configure_cpu_offload_adamw",
            lambda opt: trace.__setitem__("cpu_adamw_configured_opt", opt)
            or {"fused_enabled": 2, "forward_pipelined_leaves": 2},
        )
        monkeypatch.setattr(
            fast_stream_load,
            "install_veomni_fast_ep_stream_load",
            lambda: trace.__setitem__("fast_ep_stream_load_installed", True) or True,
        )

        mod, opt = bench._build_veomni_model_and_optimizer(
            cfg, arm="invariant_veomni_fp8", ep_size=8
        )
        assert mod is dummy
        assert opt is fake_opt
        assert trace["cpu_offload_opt_installed"] is True
        assert trace["fast_ep_stream_load_installed"] is True
        assert trace["native_fp32_params"] == [fake_fp32_param]
        assert trace["parallelize_kwargs"]["enable_fsdp_offload"] is True  # type: ignore[index]
        assert trace["parallelize_kwargs"]["extra_parallel_stream_load"] is True  # type: ignore[index]
        assert trace["parallelize_kwargs"]["broadcast_model_weights_from_rank0"] is False  # type: ignore[index]
        assert trace["opt_kwargs"]["optimizer_config"].state_offload == "none"  # type: ignore[index]
        assert trace["cpu_adamw_configured_opt"] is fake_opt
    finally:
        sys.modules.pop("_test_bench_veomni_inkling2", None)


def test_patch_verl_inkling2_hf_processor_binds_config_and_updates_reexports(monkeypatch):
    """VeRL 0.9.1 hf_processor patch accepts Inkling2Processor, binds config, and delegates others."""
    verl_tok_mod = pytest.importorskip("verl.utils.tokenizer.tokenizer")
    verl_tok_pkg = pytest.importorskip("verl.utils.tokenizer")
    verl_utils_pkg = pytest.importorskip("verl.utils")
    verl_model_cfg_mod = pytest.importorskip("verl.workers.config.model")

    import transformers
    from invariant_kernel.integrations.veomni import inkling2 as veomni_inkling2

    class Inkling2Processor:
        image_token_id = 200054

    class OtherProcessor:
        pass

    fake_cfg = object()
    fallback_calls: list[tuple[str, dict]] = []

    def _orig_hf_processor(name_or_path, **kwargs):
        fallback_calls.append((name_or_path, kwargs))
        return "FALLBACK_RESULT"

    monkeypatch.setattr(verl_tok_mod, "hf_processor", _orig_hf_processor)
    monkeypatch.setattr(verl_tok_pkg, "hf_processor", _orig_hf_processor)
    monkeypatch.setattr(verl_utils_pkg, "hf_processor", _orig_hf_processor)
    monkeypatch.setattr(verl_model_cfg_mod, "hf_processor", _orig_hf_processor)

    veomni_inkling2._patch_verl_inkling2_hf_processor()
    patched = verl_tok_mod.hf_processor
    assert getattr(patched, "_inkling2_hf_processor_patched", False) is True
    assert verl_tok_pkg.hf_processor is patched
    assert verl_utils_pkg.hf_processor is patched
    assert verl_model_cfg_mod.hf_processor is patched

    # Idempotency check
    veomni_inkling2._patch_verl_inkling2_hf_processor()
    assert verl_tok_mod.hf_processor is patched

    # Inkling2Processor path binds AutoConfig and skips fallback
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        classmethod(lambda cls, path, **kw: Inkling2Processor()),
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda cls, path, **kw: fake_cfg),
    )
    proc = verl_model_cfg_mod.hf_processor("/tmp/fake_inkling2", trust_remote_code=False)
    assert isinstance(proc, Inkling2Processor)
    assert proc.config is fake_cfg
    assert fallback_calls == []

    # Non-Inkling2 processor delegates to original hf_processor
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        classmethod(lambda cls, path, **kw: OtherProcessor()),
    )
    res = verl_tok_mod.hf_processor("/tmp/fake_other", trust_remote_code=False)
    assert res == "FALLBACK_RESULT"
    assert fallback_calls == [("/tmp/fake_other", {"trust_remote_code": False})]


def test_inkling2_export_trainable_only_exports_persistent_text_buffers_and_completes_vllm_refit(
    monkeypatch,
):
    """export_trainable_only=True + export_frozen_on_initial_sync=True must:
    - On Step 0 (first export): export trainable text params, persistent non-frozen buffers
      (e_score_correction_bias in FP32), AND frozen vision_tower params (in BF16) while
      skipping non-persistent buffers and frozen vision buffers -> 100% text + 100% visual
      vLLM refit completeness even when vLLM started with load_format='dummy'.
    - On Steps >= 1: export trainable text params + persistent text buffers ONLY, skipping
      ALL frozen vision_tower params (0 B vision traffic)."""
    import torch.nn as nn
    from types import SimpleNamespace
    from invariant_kernel.integrations.veomni import _common as veomni_common
    from invariant_kernel.integrations.veomni import inkling2 as veomni_inkling2

    # 1. Verify _wrapped_get_per_tensor_param exports frozen vision_tower params ONCE on Step 0
    # (in BF16) + persistent text buffer in FP32, and skips all vision_tower params on Step >= 1.
    class _ToyGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 8, dtype=torch.float32))
            self.register_buffer("e_score_correction_bias", torch.linspace(-0.2, 0.2, 4))
            self.register_buffer("inv_freq", torch.ones(4), persistent=False)

    class _ToyVision(nn.Module):
        def __init__(self):
            super().__init__()
            # Intentionally FP32 on actor to verify BF16 export normalization for frozen ViT.
            self.weight = nn.Parameter(torch.randn(4, 4, dtype=torch.float32), requires_grad=False)
            self.register_buffer("pos_embed", torch.ones(4))

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([nn.Module()])
            self.model.language_model.layers[0].mlp = nn.Module()
            self.model.language_model.layers[0].mlp.gate = _ToyGate()
            self.model.vision_tower = _ToyVision()
            self.config = SimpleNamespace(model_type="inkling2")

    toy = _ToyModel()
    toy._inkling2_veomni_invariant_installed = True

    veomni_ti = pytest.importorskip("verl.workers.engine.veomni.transformer_impl")
    veomni_utils = pytest.importorskip("verl.workers.engine.veomni.utils")
    veomni_common.install_veomni_invariant_engine(veomni_inkling2._INKLING2_FP8_SPEC)
    monkeypatch.setattr(
        veomni_ti.parallel_state,
        "get_parallel_state",
        lambda: SimpleNamespace(ep_enabled=False, ep_size=1, ep_rank=0, ep_group=None),
    )
    monkeypatch.setattr(
        veomni_utils,
        "get_moe_param_handler",
        lambda model_type, ep_enabled: (lambda name, t, expert_id_base=0: [(name, t)]),
    )
    monkeypatch.setattr(veomni_ti, "get_device_id", lambda: torch.device("cpu"))
    engine = SimpleNamespace(
        module=toy,
        engine_config=SimpleNamespace(forward_only=False),
    )

    # Step 0: includes frozen vision_tower params (normalized to BF16) + trainable text + FP32 bias.
    stream0, _ = veomni_ti.VeOmniEngine.get_per_tensor_param(engine)
    assert not getattr(engine, "_inkling2_initial_frozen_export_done", False)
    exported_step0 = dict(stream0)
    assert getattr(engine, "_inkling2_initial_frozen_export_done", False) is True

    assert "model.language_model.layers.0.mlp.gate.weight" in exported_step0
    assert "model.language_model.layers.0.mlp.gate.e_score_correction_bias" in exported_step0
    assert (
        exported_step0["model.language_model.layers.0.mlp.gate.e_score_correction_bias"].dtype
        is torch.float32
    )
    assert "model.vision_tower.weight" in exported_step0
    assert exported_step0["model.vision_tower.weight"].dtype is torch.bfloat16
    assert "model.language_model.layers.0.mlp.gate.inv_freq" not in exported_step0
    assert "model.vision_tower.pos_embed" not in exported_step0

    # Step 1+: skips ALL frozen vision_tower params while preserving trainable text + FP32 bias.
    stream1, _ = veomni_ti.VeOmniEngine.get_per_tensor_param(engine)
    exported_step1 = dict(stream1)
    assert "model.language_model.layers.0.mlp.gate.weight" in exported_step1
    assert "model.language_model.layers.0.mlp.gate.e_score_correction_bias" in exported_step1
    assert (
        exported_step1["model.language_model.layers.0.mlp.gate.e_score_correction_bias"].dtype
        is torch.float32
    )
    assert "model.language_model.layers.0.mlp.gate.inv_freq" not in exported_step1
    assert not any("vision_tower" in k or "visual" in k for k in exported_step1)

    # 2. Verify full 6L Inkling-2 Step-0 (text + visual) and Step-1 (text-only) refit completeness
    # against vLLM Inkling2ForConditionalGeneration.
    vllm_config_mod = pytest.importorskip("vllm.config")
    from transformers.models.inkling2 import Inkling2Config, Inkling2ForConditionalGeneration
    from invariant_kernel.integrations.vllm.inkling2.modeling import (
        Inkling2ForConditionalGeneration as VllmInkling2,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg = Inkling2Config(
        text_config={
            "num_hidden_layers": 6,
            "hidden_size": 256,
            "intermediate_size": 256,
            "moe_intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "unpadded_vocab_size": 1000,
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "attn_res_block_size": 2,
            "local_layer_ids": [0, 1, 2, 3, 4],
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
        },
        vision_config={
            "num_hidden_layers": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "text_hidden_size": 256,
        },
    )
    with torch.device("meta"):
        hf_mod = Inkling2ForConditionalGeneration(cfg)
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=cfg,
                hf_text_config=cfg.text_config,
                dtype=torch.bfloat16,
                max_model_len=2048,
                multimodal_config=None,
                enforce_eager=True,
            ),
            quant_config=None,
            cache_config=SimpleNamespace(cache_dtype="bfloat16", block_size=16),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
            ),
            compilation_config=vllm_config_mod.CompilationConfig(mode=0),
            speculative_config=None,
            additional_config={"inkling2_fp8_w8a8": True, "inkling2_fp8_use_ue8m0": True},
        )
        vllm_mod = VllmInkling2(vllm_config=vllm_cfg, prefix="")

    is_frozen = veomni_inkling2._is_inkling2_frozen_param_name
    non_persistent: set[str] = set()
    for pfx, sub in hf_mod.named_modules():
        for bkey in getattr(sub, "_non_persistent_buffers_set", ()):
            non_persistent.add(f"{pfx}.{bkey}" if pfx else bkey)

    # Step 0 refit stream: trainable text + frozen vision_tower params + persistent text buffers.
    step0_items = [
        (n, p)
        for n, p in hf_mod.named_parameters()
        if (p.requires_grad and not is_frozen(n)) or is_frozen(n)
    ] + [
        (n, b)
        for n, b in hf_mod.named_buffers()
        if n not in non_persistent and not is_frozen(n)
    ]
    assert any("vision_tower" in n for n, _ in step0_items)
    step0_non_expert = [(n, t) for n, t in step0_items if "experts." not in n]
    loaded_step0 = vllm_mod.load_weights(step0_non_expert)
    vllm_all_non_expert_params = {
        n for n, _ in vllm_mod.named_parameters() if "experts." not in n
    }
    vllm_visual_params = {n for n in vllm_all_non_expert_params if n.startswith("visual.")}
    vllm_text_params = {n for n in vllm_all_non_expert_params if not n.startswith("visual.")}
    assert vllm_visual_params, "Expected Inkling2ForConditionalGeneration to own visual.* params"
    assert sorted(vllm_visual_params - loaded_step0) == []
    assert sorted(vllm_text_params - loaded_step0) == []

    # Step 1 refit stream: trainable text + persistent text buffers ONLY (0 vision_tower params).
    step1_items = [
        (n, p)
        for n, p in hf_mod.named_parameters()
        if p.requires_grad and not is_frozen(n)
    ] + [
        (n, b)
        for n, b in hf_mod.named_buffers()
        if n not in non_persistent and not is_frozen(n)
    ]
    assert not any("vision_tower" in n or "visual" in n for n, _ in step1_items)
    loaded_step1: set[str] = set()
    for n, t in step1_items:
        if "experts." in n:
            continue
        loaded_step1 |= vllm_mod.load_weights([(n, t)])
    assert sorted(vllm_text_params - loaded_step1) == []


def test_inkling2_step0_frozen_vit_export_aborted_retry_colocated_ep_and_opt_in_isolation(
    monkeypatch,
):
    """Verify three anti-regression guards for Step-0 frozen-ViT export:
    1. Early generator abort leaves _inkling2_initial_frozen_export_done=False so retry syncs ViT.
    2. colocated_ep_3d_refit passes vision_tower.* through cleanly in BF16 alongside 3D experts
       on Step 0 and skips vision_tower.* on Step 1.
    3. export_frozen_on_initial_sync=False (Qwen3.8 PLE / other models) NEVER exports frozen
       parameters even on Step 0."""
    from dataclasses import replace
    from types import SimpleNamespace
    import torch.nn as nn

    from invariant_kernel.integrations.veomni import _common as veomni_common
    from invariant_kernel.integrations.veomni import inkling2 as veomni_inkling2

    veomni_ti = pytest.importorskip("verl.workers.engine.veomni.transformer_impl")
    veomni_common.install_veomni_invariant_engine(veomni_inkling2._INKLING2_FP8_SPEC)

    class _ToyMoEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([nn.Module()])
            self.model.language_model.layers[0].mlp = nn.Module()
            self.model.language_model.layers[0].mlp.experts = nn.Module()
            self.model.language_model.layers[0].mlp.experts.gate_up_proj = nn.Parameter(
                torch.randn(2, 8, 4, dtype=torch.bfloat16)
            )
            self.model.vision_tower = nn.Module()
            self.model.vision_tower.patch_weight = nn.Parameter(
                torch.randn(4, 4, dtype=torch.float32), requires_grad=False
            )
            self.config = SimpleNamespace(model_type="inkling2")

    toy = _ToyMoEModel()
    toy._inkling2_veomni_invariant_installed = True

    veomni_utils = pytest.importorskip("verl.workers.engine.veomni.utils")
    monkeypatch.setattr(
        veomni_ti.parallel_state,
        "get_parallel_state",
        lambda: SimpleNamespace(ep_enabled=False, ep_size=1, ep_rank=0, ep_group=None),
    )
    monkeypatch.setattr(
        veomni_utils,
        "get_moe_param_handler",
        lambda model_type, ep_enabled: (lambda name, t, expert_id_base=0: [(name, t)]),
    )
    monkeypatch.setattr(veomni_ti, "get_device_id", lambda: torch.device("cpu"))

    colocated_cfg = veomni_common.ColocatedRolloutEpConfig(
        rollout_ep_size=1,
        rollout_ep_rank=0,
        use_shm=False,
        bucket_size_bytes=None,
    )
    gather_calls: list[tuple[int, int]] = []

    def _fake_gather(tensor, *, actor_ep_size, actor_ep_rank, ep_group, rollout_ep_size, group_owners):
        del actor_ep_rank, ep_group, group_owners
        gather_calls.append((actor_ep_size, rollout_ep_size))
        return tensor

    monkeypatch.setattr(veomni_common, "gather_colocated_ep_expert_tensor", _fake_gather)
    engine = SimpleNamespace(
        module=toy,
        engine_config=SimpleNamespace(forward_only=False),
    )

    # 1. Aborted Step-0 stream must NOT flip _inkling2_initial_frozen_export_done to True.
    aborted_stream, _ = veomni_ti.VeOmniEngine.get_per_tensor_param(
        engine, colocated_rollout_ep=colocated_cfg
    )
    first_key, _ = next(aborted_stream)
    assert first_key == "model.language_model.layers.0.mlp.experts.gate_up_proj"
    aborted_stream.close()
    assert not getattr(engine, "_inkling2_initial_frozen_export_done", False)

    # 2. Retried Step-0 under colocated_ep_3d_refit exports BOTH 3D experts (via colocated gather)
    #    AND frozen vision_tower.* (in BF16, bypassing expert gather), with 0 dropped keys.
    gather_calls.clear()
    step0_stream, _ = veomni_ti.VeOmniEngine.get_per_tensor_param(
        engine, colocated_rollout_ep=colocated_cfg
    )
    step0_exported = dict(step0_stream)
    assert getattr(engine, "_inkling2_initial_frozen_export_done", False) is True
    assert set(step0_exported.keys()) == {
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.vision_tower.patch_weight",
    }
    assert step0_exported["model.vision_tower.patch_weight"].dtype is torch.bfloat16
    assert torch.equal(
        step0_exported["model.vision_tower.patch_weight"],
        toy.model.vision_tower.patch_weight.detach().to(torch.bfloat16),
    )
    assert len(gather_calls) == 1  # Only the 3D expert tensor used colocated gather.

    # Step 1 skips frozen vision_tower.* completely.
    step1_stream, _ = veomni_ti.VeOmniEngine.get_per_tensor_param(
        engine, colocated_rollout_ep=colocated_cfg
    )
    step1_exported = dict(step1_stream)
    assert set(step1_exported.keys()) == {
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
    }

    # 3. Opt-in isolation: a spec with export_frozen_on_initial_sync=False (e.g., Qwen3.8 PLE)
    #    must NEVER export frozen parameters even on Step 0.
    class _DummyEngineCls:
        def _build_model_optimizer(self, *args, **kwargs):
            return None

        def get_per_tensor_param(self, *args, **kwargs):
            raise AssertionError("Should be intercepted by export_trainable_only")

    isolated_spec = replace(
        veomni_inkling2._INKLING2_SPEC,
        attr_prefix="_test_isolated_ple",
        publication_patch_attr="_test_isolated_ple_publication_patched",
        export_trainable_only=True,
        export_frozen_on_initial_sync=False,
    )
    monkeypatch.setattr(veomni_ti, "VeOmniEngine", _DummyEngineCls)
    veomni_common.install_veomni_invariant_engine(isolated_spec)

    isolated_toy = _ToyMoEModel()
    isolated_toy._test_isolated_ple_veomni_invariant_installed = True
    isolated_engine = _DummyEngineCls()
    isolated_engine.module = isolated_toy
    isolated_engine.engine_config = SimpleNamespace(forward_only=False)
    iso_stream, _ = isolated_engine.get_per_tensor_param()
    iso_exported = dict(iso_stream)
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in iso_exported
    assert not any("vision_tower" in k for k in iso_exported)
