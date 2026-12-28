# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Sequence-packing (``use_remove_padding=True``) contracts and SM100 parity for Qwen3.8.

Covers:
1. CPU contracts: ``qwen38_rl_contract.validate_config``, ``fsdp.validate_engine``,
   ``row_metadata`` (2-D and 4-axis MRoPE packed positions, right-padded packed
   rows, malformed jump rejection, checkpoint replay), and ``output_policy``
   jagged scoring/entropy.
2. SM100 GPU ``0-ULP`` forward parity (``F_packed == F_padded == P``) and Gate-2
   backward isolation/parity across QSA (including ``> 2052`` sparse selection,
   non-4-divisible tails, permuted sequence order, scrambled 64-token paged TP4
   rollout ``P``, and single-launch CuTe backward), GDN, PLE, 4-stream Gated
   Residual, Top-10 MoE, chunked LM head, single-GPU FSDP2 ``fully_shard``, and
   selective QSA gradient checkpointing (``>= 2048`` tokens).
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import importlib.util
import torch
from torch.utils.checkpoint import checkpoint

_verl_or_full = (
    pytest.mark.full if importlib.util.find_spec("verl") is None else (lambda fn: fn)
)


from _shared.cuda import has_sm100 as _has_sm100
from _shared.numerics import diff_bits as _diff_bits
from _shared.numerics import cos_sim as _cos_sim
from _shared.numerics import rel_l2 as _rel_l2
from _shared.refs import segment_slices as _segment_slices

def _has_qwen4_exp() -> bool:
    try:
        from transformers import Qwen4ExpForCausalLM  # noqa: F401
    except ImportError:
        return False
    return True


_sm100_only = pytest.mark.skipif(
    not _has_sm100(),
    reason="Requires NVIDIA B200 (SM100) GPU",
)

_sm100_qwen4_only = pytest.mark.skipif(
    not (_has_sm100() and _has_qwen4_exp()),
    reason="Requires NVIDIA B200 (SM100) GPU and Transformers Qwen4Exp",
)


def _enable_vllm_batch_invariant() -> None:
    try:
        from vllm.model_executor.determinism.batch_invariant import (
            enable_batch_invariant_mode,
        )
    except ModuleNotFoundError:
        from vllm.model_executor.layers.batch_invariant import (
            enable_batch_invariant_mode,
        )
    enable_batch_invariant_mode()


def _make_qwen38_text_config(**overrides):
    from transformers import Qwen4ExpTextConfig

    params = {
        "vocab_size": 248320,
        "hidden_size": 2560,
        "num_hidden_layers": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "output_gate_type": "sigmoid",
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "norm_topk_prob": True,
        "hc_count": 4,
        "hc_lowrank": 320,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "eos_token_id": 248044,
        "tie_word_embeddings": False,
        "dtype": torch.bfloat16,
    }
    params.update(overrides)
    cfg = Qwen4ExpTextConfig(**params)
    cfg._attn_implementation = "eager"
    return cfg


def _valid_qwen38_rl_config(use_remove_padding):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import (
        EXTERNAL_LIB,
        WORKER_EXTENSION,
        WORKER_HOOK,
    )

    return {
        "trainer": {"nnodes": 1, "n_gpus_per_node": 8},
        "data": {
            "train_batch_size": 8,
            "max_prompt_length": 2048,
            "max_response_length": 2048,
        },
        "algorithm": {"rollout_correction": {"bypass_mode": False}},
        "ray_kwargs": {
            "ray_init": {"runtime_env": {"worker_process_setup_hook": WORKER_HOOK, "env_vars": {}}}
        },
        "actor_rollout_ref": {
            "model": {
                "external_lib": EXTERNAL_LIB,
                "use_remove_padding": use_remove_padding,
                "use_fused_kernels": False,
                "use_liger": False,
            },
            "actor": {
                "strategy": "fsdp2",
                "ppo_mini_batch_size": 8,
                "ppo_micro_batch_size_per_gpu": 1,
                "fsdp_config": {
                    "fsdp_size": 8,
                    "model_dtype": "fp32",
                    "ulysses_sequence_parallel_size": 1,
                },
            },
            "ref": {
                "strategy": "fsdp2",
                "log_prob_micro_batch_size_per_gpu": 1,
                "fsdp_config": {
                    "fsdp_size": 8,
                    "model_dtype": "fp32",
                    "ulysses_sequence_parallel_size": 1,
                },
            },
            "rollout": {
                "n": 1,
                "temperature": 1.0,
                "top_k": -1,
                "top_p": 1.0,
                "val_kwargs": {"temperature": 0.6, "top_k": -1, "top_p": 0.95, "do_sample": True},
                "tensor_model_parallel_size": 4,
                "expert_parallel_size": 4,
                "data_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "enable_prefix_caching": True,
                "enable_chunked_prefill": False,
                "enable_sleep_mode": True,
                "free_cache_engine": True,
                "calculate_log_probs": True,
                "log_prob_micro_batch_size_per_gpu": 1,
                "max_model_len": 4096,
                "max_num_batched_tokens": 4096,
                "engine_kwargs": {
                    "vllm": {
                        "worker_extension_cls": WORKER_EXTENSION,
                        "kernel_config": {"moe_backend": "triton"},
                        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                        "scheduler_cls": "invariant_kernel.integrations.vllm.qwen3_8.scheduler.WholePrefillAsyncScheduler",
                    }
                },
            },
        },
    }


@pytest.mark.parametrize("use_remove_padding", [False, True])
def test_qwen38_rl_contract_accepts_dense_and_packed_modes(use_remove_padding: bool):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import validate_config

    result = validate_config(_valid_qwen38_rl_config(use_remove_padding))
    assert result["training_world_size"] == 8
    assert result["TP"] == 4 and result["EP"] == 4


@pytest.mark.parametrize("bad_value", [None, 1, 0, "true"])
def test_qwen38_rl_contract_rejects_non_boolean_remove_padding(bad_value):
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import validate_config

    with pytest.raises(RuntimeError, match="use_remove_padding"):
        validate_config(_valid_qwen38_rl_config(bad_value))


def test_qwen38_packed_row_metadata_2d_mrope_right_pad_and_checkpoint_replay():
    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _gdn_right_padded_lengths as _right_padded_lengths,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import (
        current_rows,
        install_row_metadata,
        prepare_rows,
    )

    pos_2d = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2, 3]], dtype=torch.long)
    rows = prepare_rows(None, 1, 9, "cpu", validator=_right_padded_lengths, position_ids=pos_2d)
    assert rows.packed is True
    assert rows.batch == 1
    assert rows.num_sequences == 3
    assert rows.lengths == [3, 2, 4]
    assert rows.cu_seqlens.tolist() == [0, 3, 5, 9]

    # 4-axis MRoPE positions [4, 1, T] where spatial axes repeat across vision tokens.
    mrope = torch.stack(
        [
            pos_2d,
            torch.tensor([[0, 0, 0, 0, 1, 0, 0, 1, 1]], dtype=torch.long),
            torch.tensor([[0, 1, 1, 0, 0, 0, 1, 0, 1]], dtype=torch.long),
            pos_2d,
        ],
        dim=0,
    )
    rows_mm = prepare_rows(None, 1, 9, "cpu", validator=_right_padded_lengths, position_ids=mrope)
    assert rows_mm.packed is True
    assert rows_mm.lengths == [3, 2, 4]

    # Packed row with right-padded tail [1, 12] -> valid_tokens == 9.
    pad_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    pos_pad = torch.cat([pos_2d, torch.zeros((1, 3), dtype=torch.long)], dim=1)
    rows_pad = prepare_rows(
        pad_mask, 1, 12, "cpu", validator=_right_padded_lengths, position_ids=pos_pad
    )
    assert rows_pad.packed is True
    assert rows_pad.lengths == [3, 2, 4]
    assert rows_pad.valid_tokens == 9
    x_pad = torch.arange(24.0).reshape(1, 12, 2).requires_grad_()
    y_pad = rows_pad.scatter(rows_pad.pack(x_pad) * 2.0)
    assert torch.count_nonzero(y_pad[:, 9:]) == 0
    y_pad.sum().backward()
    assert torch.count_nonzero(x_pad.grad[:, 9:]) == 0

    # Malformed packed jumps must fail closed.
    for bad_pos in (
        torch.tensor([[1, 2, 3]], dtype=torch.long),
        torch.tensor([[0, 1, 3]], dtype=torch.long),
        torch.tensor([[0, 2, 0]], dtype=torch.long),
    ):
        with pytest.raises(RuntimeError):
            prepare_rows(None, 1, 3, "cpu", validator=_right_padded_lengths, position_ids=bad_pos)

    # Checkpoint replay preserves invocation-owned packed lengths across interleaved calls.
    seen: list[tuple[bool, tuple[int, ...]]] = []

    class Layer(torch.nn.Module):
        def forward(self, x, **kwargs):
            r = current_rows()
            seen.append((r.packed, tuple(r.lengths)))
            return r.scatter(r.pack(x).sin())

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer()])

        def forward(self, inputs_embeds=None, **kwargs):
            return checkpoint(self.layers[0], inputs_embeds, use_reentrant=False, **kwargs)

    text = Text()
    install_row_metadata(text, validator=_right_padded_lengths)
    xp = torch.randn(1, 9, 4, requires_grad=True)
    xd = torch.randn(2, 4, 4, requires_grad=True)
    out_p = text(inputs_embeds=xp, attention_mask=None, position_ids=pos_2d)
    _ = text(inputs_embeds=xd, attention_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]))
    out_p.sum().backward()
    assert seen == [(True, (3, 2, 4)), (False, (3, 4)), (True, (3, 2, 4))]
    assert current_rows() is None


@_verl_or_full
def test_qwen38_output_policy_supports_packed_remove_padding_and_entropy(
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("verl")
    from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker

    setup_worker()
    from verl.utils import torch_functional as verl_functional
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import (
        install_qwen38_invariant_logprobs,
    )
    from invariant_kernel.integrations.verl.qwen3_8.output_policy import (
        install_qwen38_output_policy,
    )

    monkeypatch.setattr(FSDPEngineWithLMHead, "prepare_model_inputs", FSDPEngineWithLMHead.prepare_model_inputs)
    monkeypatch.setattr(FSDPEngineWithLMHead, "prepare_model_outputs", FSDPEngineWithLMHead.prepare_model_outputs)
    monkeypatch.setattr(verl_functional, "entropy_from_logits", verl_functional.entropy_from_logits)
    install_qwen38_invariant_logprobs(strict=True)
    install_qwen38_output_policy()

    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen4_exp"),
        tokenizer=range(248077),
        processor=SimpleNamespace(image_token_id=248056, video_token_id=248057),
    )
    engine = SimpleNamespace(
        model_config=cfg,
        engine_config=SimpleNamespace(
            batch_invariant=False,
            entropy_checkpointing=False,
            entropy_from_logits_with_chunking=False,
        ),
        use_ulysses_sp=False,
        pad_to_length=None,
        _get_packed_pad_size=lambda _n: 0,
        _gather_and_unpad_packed=lambda tensor, _pad: tensor,
        ulysses_sequence_parallel_size=1,
        compute_entropy_from_logits=lambda logits: torch.distributions.Categorical(
            logits=logits.float()
        ).entropy(),
    )

    s0 = torch.tensor([11, 12, 13], dtype=torch.long)
    s1 = torch.tensor([21, 22], dtype=torch.long)
    nested_ids = torch.nested.nested_tensor([s0, s1], layout=torch.jagged)
    nested_pos = torch.nested.nested_tensor(
        [torch.arange(3, dtype=torch.long), torch.arange(2, dtype=torch.long)],
        layout=torch.jagged,
    )
    micro = {
        "input_ids": nested_ids,
        "position_ids": nested_pos,
        "temperature": torch.tensor([0.8, 1.2], dtype=torch.float32),
        "use_remove_padding": True,
        "calculate_entropy": True,
    }
    model_inputs, output_args = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro)
    assert model_inputs["input_ids"].shape == (1, 5)
    assert model_inputs["attention_mask"] is None
    req = model_inputs["_qwen38_scoring"]
    assert req.indices.tolist() == [0, 1, 2, 3, 4]
    assert req.labels.shape == (5,)
    assert req.calculate_entropy is True

    # Chunked qwen38_scores output -> jagged nested tensors matching micro_batch offsets.
    fake_scores = {
        "log_probs": torch.randn(5, dtype=torch.float32, requires_grad=True),
        "entropy": torch.randn(5, dtype=torch.float32, requires_grad=True),
    }
    jagged_out = FSDPEngineWithLMHead.prepare_model_outputs(
        engine, {"qwen38_scores": fake_scores}, output_args, micro, None
    )
    assert jagged_out["log_probs"].offsets().tolist() == [0, 3, 5]
    assert jagged_out["entropy"].offsets().tolist() == [0, 3, 5]

    # Materialized logits fallback under use_remove_padding=True masks illegal vocab & backprops.
    logits = torch.randn(1, 5, 248320, dtype=torch.bfloat16, requires_grad=True)
    mat_out = FSDPEngineWithLMHead.prepare_model_outputs(
        engine, SimpleNamespace(logits=logits), output_args, micro, None
    )
    (-mat_out["log_probs"].values().mean() - 0.01 * mat_out["entropy"].values().mean()).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[..., 248077:]) == 0
    assert torch.count_nonzero(logits.grad[..., [248056, 248057]]) == 0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_qwen4_only
def test_qwen38_qsa_packed_vs_padded_vs_paged_rollout_and_backward():
    """Verify QSA >2052 sparse selection, block-0 origins, TP4 paged rollout P, and CuTe backward."""
    from transformers import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention,
        Qwen4ExpTextRotaryEmbedding,
    )

    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _gdn_right_padded_lengths,
        _qsa_contiguous_forward,
        install_qwen38_attention_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import (
        _ACTIVE_ROWS,
        prepare_rows,
    )
    from invariant_kernel.kernels.qwen38.linear import (
        qwen38_attention_tp4_tree,
        qwen38_bf16_linear_forward,
    )
    from invariant_kernel.kernels.qwen38.qsa.qsa import (
        qwen38_qsa_fixed_sparse_paged_attention,
    )
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        qwen38_qsa_contiguous_qk_gate,
    )
    from invariant_kernel.kernels.qwen38.qsa.cute_fwd import (
        qwen38_qsa_apply_sigmoid_gate,
    )

    _enable_vllm_batch_invariant()
    device = torch.device("cuda")
    torch.manual_seed(3811)

    cfg = _make_qwen38_text_config(
        num_hidden_layers=2,
        layer_types=["linear_attention", "indexed_attention"],
        ple_layer_ids=[],
    )
    attn = Qwen4ExpTextAttention(cfg, layer_idx=1).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for p in attn.parameters():
            p.normal_(0.0, 0.02)
        attn.q_norm.weight.uniform_(-0.05, 0.05)
        attn.k_norm.weight.uniform_(-0.05, 0.05)
        attn.indexer.q_layernorm.weight.uniform_(-0.05, 0.05)
        attn.indexer.k_layernorm.weight.uniform_(-0.05, 0.05)
    install_qwen38_attention_hf_forward(attn, strict=False)
    rotary = Qwen4ExpTextRotaryEmbedding(config=cfg).to(device=device)

    # 2180 > 2052 exercises true sparse top-512 block selection + cutoff ties;
    # 53 % 4 == 1 and 619 % 4 == 3 exercise non-4-divisible tails and multi-req tiles.
    lengths = [53, 2180, 619]
    total = sum(lengths)
    max_len = max(lengths)
    batch = len(lengths)
    seg_slices = _segment_slices(lengths)

    seq_h = [torch.randn(L, 2560, device=device, dtype=torch.bfloat16) * 0.25 for L in lengths]
    seq_pos = [torch.arange(L, device=device, dtype=torch.long) for L in lengths]

    packed_h = torch.cat(seq_h, dim=0).unsqueeze(0)
    packed_pos_2d = torch.cat(seq_pos, dim=0).unsqueeze(0)
    packed_pos_3d = packed_pos_2d.unsqueeze(0).expand(3, 1, total)
    packed_cos, packed_sin = rotary(packed_h, packed_pos_3d)
    packed_cos, packed_sin = packed_cos.to(torch.bfloat16), packed_sin.to(torch.bfloat16)
    packed_rows = prepare_rows(
        None, 1, total, device, validator=_gdn_right_padded_lengths, position_ids=packed_pos_2d
    )

    dense_h = torch.zeros((batch, max_len, 2560), device=device, dtype=torch.bfloat16)
    dense_mask = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    dense_pos_2d = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    for r, (L, h_s, p_s) in enumerate(zip(lengths, seq_h, seq_pos, strict=True)):
        dense_h[r, :L] = h_s
        dense_mask[r, :L] = 1
        dense_pos_2d[r, :L] = p_s
    dense_cos, dense_sin = rotary(dense_h, dense_pos_2d.unsqueeze(0).expand(3, batch, max_len))
    dense_cos, dense_sin = dense_cos.to(torch.bfloat16), dense_sin.to(torch.bfloat16)
    dense_rows = prepare_rows(
        dense_mask, batch, max_len, device, validator=_gdn_right_padded_lengths, position_ids=dense_pos_2d
    )

    with torch.inference_mode():
        out_packed, sel_packed = _qsa_contiguous_forward(
            attn,
            packed_h,
            (packed_cos, packed_sin),
            None,
            return_selected=True,
            _packed_rows=packed_rows,
        )
        tok = _ACTIVE_ROWS.set(dense_rows)
        try:
            out_padded, sel_padded = _qsa_contiguous_forward(
                attn,
                dense_h,
                (dense_cos, dense_sin),
                dense_mask,
                return_selected=True,
            )
        finally:
            _ACTIVE_ROWS.reset(tok)

        sel_padded_valid = dense_rows.pack(sel_padded.view(batch, max_len, -1))
        out_padded_valid = dense_rows.pack(out_padded)
        assert torch.equal(sel_packed, sel_padded_valid)
        assert _diff_bits(out_packed.squeeze(0), out_padded_valid) == 0

        # Permuted sequence order [619, 53, 2180] -> 0-ULP per sequence.
        perm = [2, 0, 1]
        perm_lens = [lengths[i] for i in perm]
        perm_h = torch.cat([seq_h[i] for i in perm], dim=0).unsqueeze(0)
        perm_pos_2d = torch.cat([seq_pos[i] for i in perm], dim=0).unsqueeze(0)
        perm_cos, perm_sin = rotary(perm_h, perm_pos_2d.unsqueeze(0).expand(3, 1, total))
        perm_cos, perm_sin = perm_cos.to(torch.bfloat16), perm_sin.to(torch.bfloat16)
        perm_rows = prepare_rows(
            None, 1, total, device, validator=_gdn_right_padded_lengths, position_ids=perm_pos_2d
        )
        out_perm = attn(
            perm_h, (perm_cos, perm_sin), None, _qwen38_rows=perm_rows
        )[0].squeeze(0)
        for perm_sl, orig_idx in zip(_segment_slices(perm_lens), perm, strict=True):
            assert _diff_bits(out_perm[perm_sl], out_packed.squeeze(0)[seg_slices[orig_idx]]) == 0

        # TP4 paged rollout P (scrambled 64-token physical pages + 4-rank tree sum): 0-ULP!
        flat_h = packed_h.squeeze(0)
        q_gate_p = qwen38_bf16_linear_forward(flat_h, attn.q_proj.weight)
        raw_k_p = qwen38_bf16_linear_forward(flat_h, attn.k_proj.weight)
        val_p = qwen38_bf16_linear_forward(flat_h, attn.v_proj.weight).view(total, 2, 256)
        q_p, k_p, gate_p = qwen38_qsa_contiguous_qk_gate(
            q_gate_p,
            raw_k_p,
            packed_cos.reshape(total, 64),
            packed_sin.reshape(total, 64),
            attn.q_norm.weight,
            attn.k_norm.weight,
            eps=float(attn.q_norm.eps),
        )
        page_size = 64
        pages_per_req = [(L + page_size - 1) // page_size for L in lengths]
        max_pages = max(pages_per_req)
        total_pages = sum(pages_per_req) + 5
        perm_pages = torch.randperm(total_pages, dtype=torch.int32, device=device)
        k_caches = [
            torch.randn(total_pages, page_size, 1, 256, device=device, dtype=torch.bfloat16)
            for _ in range(2)
        ]
        v_caches = [
            torch.randn(total_pages, page_size, 1, 256, device=device, dtype=torch.bfloat16)
            for _ in range(2)
        ]
        block_table = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
        token_to_req = torch.repeat_interleave(
            torch.arange(batch, dtype=torch.int32, device=device),
            torch.tensor(lengths, dtype=torch.int32, device=device),
        )
        cursor = 0
        for r, (L, sl, n_pg) in enumerate(zip(lengths, seg_slices, pages_per_req, strict=True)):
            req_pages = perm_pages[cursor : cursor + n_pg]
            cursor += n_pg
            block_table[r, :n_pg] = req_pages
            for pos in range(L):
                pg = int(req_pages[pos // page_size].item())
                off = pos % page_size
                for kv_h in range(2):
                    k_caches[kv_h][pg, off, 0].copy_(k_p[sl][pos, kv_h])
                    v_caches[kv_h][pg, off, 0].copy_(val_p[sl][pos, kv_h])

        rank_partials = []
        o_w = attn.o_proj.weight
        for rank in range(4):
            kv_h = rank // 2
            q_rank = q_p[:, rank * 6 : (rank + 1) * 6, :].contiguous()
            g_rank = gate_p[:, rank * 6 : (rank + 1) * 6, :].contiguous()
            attn_rank = qwen38_qsa_fixed_sparse_paged_attention(
                q_rank, k_caches[kv_h], v_caches[kv_h], sel_packed, block_table, token_to_req
            ).reshape(total, 1536)
            qwen38_qsa_apply_sigmoid_gate(attn_rank, g_rank.reshape(total, 1536), out=attn_rank)
            w_rank = o_w[:, rank * 1536 : (rank + 1) * 1536].contiguous()
            rank_partials.append(qwen38_bf16_linear_forward(attn_rank, w_rank))
        out_rollout_p = qwen38_attention_tp4_tree(torch.stack(rank_partials, dim=0))
        assert _diff_bits(out_packed.squeeze(0), out_rollout_p) == 0

    # Backward isolation: loss on sequence 1 must leave zero gradient on sequence 0 & 2.
    attn.zero_grad(set_to_none=True)
    hp_iso = packed_h.detach().clone().requires_grad_(True)
    out_iso = attn(hp_iso, (packed_cos, packed_sin), None, _qwen38_rows=packed_rows)[0]
    out_iso[0, seg_slices[1]].float().sum().backward()
    assert hp_iso.grad is not None
    assert float(hp_iso.grad[0, seg_slices[0]].abs().max().item()) == 0.0
    assert float(hp_iso.grad[0, seg_slices[2]].abs().max().item()) == 0.0
    assert float(hp_iso.grad[0, seg_slices[1]].abs().max().item()) > 0.0

    # Full Gate-2 backward parity: packed vs padded (SavedQsaBody CuTe SM100 backward).
    dy_valid = torch.randn(total, 2560, device=device, dtype=torch.bfloat16) * 0.1
    attn.zero_grad(set_to_none=True)
    hp_bwd = packed_h.detach().clone().requires_grad_(True)
    out_p_bwd = attn(hp_bwd, (packed_cos, packed_sin), None, _qwen38_rows=packed_rows)[0]
    assert _diff_bits(out_p_bwd.detach(), out_packed) == 0
    (out_p_bwd.squeeze(0).float() * dy_valid.float()).sum().backward()
    grads_packed = {
        n: p.grad.detach().clone() for n, p in attn.named_parameters() if p.grad is not None
    }
    dx_packed = hp_bwd.grad.detach().squeeze(0).clone()

    attn.zero_grad(set_to_none=True)
    hd_bwd = dense_h.detach().clone().requires_grad_(True)
    tok = _ACTIVE_ROWS.set(dense_rows)
    try:
        out_d_bwd = attn(hd_bwd, (dense_cos, dense_sin), dense_mask)[0]
    finally:
        _ACTIVE_ROWS.reset(tok)
    dy_dense = dense_rows.scatter(dy_valid)
    (out_d_bwd.float() * dy_dense.float()).sum().backward()
    grads_padded = {
        n: p.grad.detach().clone() for n, p in attn.named_parameters() if p.grad is not None
    }
    dx_padded = dense_rows.pack(hd_bwd.grad.detach())

    assert _cos_sim(dx_packed, dx_padded) > 0.9999
    assert _rel_l2(dx_packed, dx_padded) < 2e-3
    for name, gp in grads_packed.items():
        gd = grads_padded[name]
        assert _cos_sim(gp, gd) > 0.9999, f"{name}: cos={_cos_sim(gp, gd)}"
        assert _rel_l2(gp, gd) < 2e-3, f"{name}: rel_l2={_rel_l2(gp, gd)}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_qwen4_only
def test_qwen38_gdn_ple_gr_moe_packed_vs_padded_vs_rollout_and_backward():
    """Verify Qwen3.8 GDN, PLE (with non-zero dilated conv), GR, and Top-10 MoE under packing."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextGatedDeltaNet,
        Qwen4ExpTextGatedResidual,
        Qwen4ExpTextPLELayer,
        Qwen4ExpTextSparseMoeBlock,
    )

    from invariant_kernel.integrations.transformers.qwen3_5.native_backward import (
        gdn_native_conv_fla_backward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _gdn_right_padded_lengths,
        install_qwen38_attention_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
        install_qwen38_gated_residual_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
        install_qwen38_moe_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.ple import (
        install_qwen38_ple_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import (
        _ACTIVE_ROWS,
        prepare_rows,
    )
    from invariant_kernel.kernels.gdn.ops import gdn_native_chunk_synced

    _enable_vllm_batch_invariant()
    device = torch.device("cuda")
    torch.manual_seed(3812)

    lengths = [29, 132, 85]
    total = sum(lengths)
    max_len = max(lengths)
    batch = len(lengths)
    seg_slices = _segment_slices(lengths)

    pos_packed = torch.cat([torch.arange(L, device=device) for L in lengths]).unsqueeze(0)
    packed_rows = prepare_rows(
        None, 1, total, device, validator=_gdn_right_padded_lengths, position_ids=pos_packed
    )
    dense_mask = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    dense_pos = torch.zeros((batch, max_len), device=device, dtype=torch.long)
    for r, L in enumerate(lengths):
        dense_mask[r, :L] = 1
        dense_pos[r, :L] = torch.arange(L, device=device)
    dense_rows = prepare_rows(
        dense_mask, batch, max_len, device, validator=_gdn_right_padded_lengths, position_ids=dense_pos
    )

    cfg = _make_qwen38_text_config(
        num_hidden_layers=2,
        layer_types=["linear_attention", "indexed_attention"],
        ple_layer_ids=[1],
        ngram_vocab_size_base=1024,
        make_ngram_vocab_size_divisible_by=64,
    )

    # 1. GDN: F_packed == F_padded == P (state_mode="pool") + backward isolation & parity.
    gdn = Qwen4ExpTextGatedDeltaNet(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for name, p in gdn.named_parameters():
            if name == "A_log":
                p.data = torch.empty_like(p, dtype=torch.float32).uniform_(-3.0, -0.5)
            elif name == "dt_bias":
                p.uniform_(-0.05, 0.05)
            else:
                p.normal_(0.0, 0.02)
    install_qwen38_attention_hf_forward(gdn, strict=False)

    seq_x = [torch.randn(L, 2560, device=device, dtype=torch.bfloat16) * 0.25 for L in lengths]
    x_packed = torch.cat(seq_x, dim=0).unsqueeze(0)
    x_dense = dense_rows.scatter(x_packed.squeeze(0))

    with torch.inference_mode():
        out_gdn_packed = gdn(x_packed, attention_mask=None, _qwen38_rows=packed_rows)
        out_gdn_padded = gdn(x_dense, attention_mask=dense_mask, _qwen38_rows=dense_rows)
        assert _diff_bits(out_gdn_packed.squeeze(0), dense_rows.pack(out_gdn_padded)) == 0

        # Rollout P (Causal-WY Decision 0016): 0-ULP with F_packed + Gate-2 fidelity vs legacy pool!
        from invariant_kernel.kernels.gdn.causal_wy_prefill import causal_wy_prefill_varlen

        cu = packed_rows.cu_seqlens
        qkv_p = gdn.in_proj_qkv(x_packed.squeeze(0))
        z_p = gdn.in_proj_z(x_packed.squeeze(0)).view(-1, 48, 128)
        b_p = gdn.in_proj_b(x_packed.squeeze(0))
        a_p = gdn.in_proj_a(x_packed.squeeze(0))
        mixed_p = gdn_native_conv_fla_backward(
            qkv_p, gdn.conv1d.weight.squeeze(1).contiguous(), getattr(gdn.conv1d, "bias", None),
            cu_seqlens=cu, activation=gdn.activation,
        )
        e_pool = torch.zeros((len(lengths), 48, 128, 128), dtype=torch.float32, device=device)
        core_p_cwy, _ = causal_wy_prefill_varlen(
            a=a_p, b=b_p, A_log=gdn.A_log, dt_bias=gdn.dt_bias,
            cu_seqlens=cu, Hk=16, Hv=48, y=mixed_p, lens_host=list(lengths), out_E=e_pool,
        )
        out_gdn_p = gdn.out_proj(gdn.norm(core_p_cwy.view(-1, 48, 128), z_p).view(-1, 6144))
        assert _diff_bits(out_gdn_packed.squeeze(0), out_gdn_p) == 0

        qp, kp, vp = torch.split(mixed_p, (2048, 2048, 6144), dim=-1)
        core_pool = gdn_native_chunk_synced(
            qp.contiguous().view(1, -1, 16, 128),
            kp.contiguous().view(1, -1, 16, 128),
            vp.contiguous().view(1, -1, 48, 128),
            a_p, b_p, gdn.A_log, gdn.dt_bias, cu_seqlens=cu, state_mode="pool",
        ).view(-1, 48, 128)
        out_gdn_pool = gdn.out_proj(gdn.norm(core_pool, z_p).view(-1, 6144))
        assert _cos_sim(out_gdn_packed.squeeze(0), out_gdn_pool) > 0.9999

    gdn.zero_grad(set_to_none=True)
    xp_iso = x_packed.detach().clone().requires_grad_(True)
    y_iso = gdn(xp_iso, attention_mask=None, _qwen38_rows=packed_rows)
    y_iso[0, seg_slices[1]].float().sum().backward()
    assert float(xp_iso.grad[0, seg_slices[0]].abs().max().item()) == 0.0
    assert float(xp_iso.grad[0, seg_slices[2]].abs().max().item()) == 0.0

    dy_gdn = torch.randn(total, 2560, device=device, dtype=torch.bfloat16) * 0.1
    gdn.zero_grad(set_to_none=True)
    xp_g = x_packed.detach().clone().requires_grad_(True)
    (gdn(xp_g, attention_mask=None, _qwen38_rows=packed_rows).squeeze(0).float() * dy_gdn.float()).sum().backward()
    dx_gdn_p = xp_g.grad.detach().squeeze(0).clone()
    gw_gdn_p = {n: p.grad.detach().clone() for n, p in gdn.named_parameters() if p.grad is not None}

    gdn.zero_grad(set_to_none=True)
    xd_g = x_dense.detach().clone().requires_grad_(True)
    (gdn(xd_g, attention_mask=dense_mask, _qwen38_rows=dense_rows).float() * dense_rows.scatter(dy_gdn).float()).sum().backward()
    dx_gdn_d = dense_rows.pack(xd_g.grad.detach())
    assert _cos_sim(dx_gdn_p, dx_gdn_d) > 0.9999
    assert _rel_l2(dx_gdn_p, dx_gdn_d) < 2e-3
    for name, gp in gw_gdn_p.items():
        gd = dict(gdn.named_parameters())[name].grad.detach()
        assert _cos_sim(gp, gd) > 0.9999, name

    # 2. PLE (non-EOS boundary tokens + non-zero dilated conv1d.weight): 0-ULP & zero bleed!
    ple = Qwen4ExpTextPLELayer(cfg, layer_idx=1, ple_layer_index=0).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        ple.ple_embedding.ngram_embedding.weight.normal_(0.0, 0.05)
        ple.key_proj.weight.normal_(0.0, 0.02)
        ple.value_proj.weight.normal_(0.0, 0.02)
        ple.norm_key.weight.uniform_(-0.05, 0.05)
        ple.norm_query.weight.uniform_(-0.05, 0.05)
        ple.norm_conv.weight.uniform_(-0.05, 0.05)
        ple.conv1d.weight.normal_(0.0, 0.1)
    install_qwen38_ple_hf_forward(ple, strict=True)

    # Ensure sequence 0 & 1 do NOT end in eos_token_id so packed n-gram hashing would leak without reset!
    eos_id = int(cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id)
    seq_ids = [torch.randint(10, 5000, (L,), device=device) for L in lengths]
    for ids_s in seq_ids:
        ids_s[ids_s == eos_id] = 42
    ids_packed = torch.cat(seq_ids, dim=0).unsqueeze(0)
    ids_dense = torch.full((batch, max_len), eos_id, dtype=torch.long, device=device)
    for r, (L, ids_s) in enumerate(zip(lengths, seq_ids, strict=True)):
        ids_dense[r, :L] = ids_s

    h_ple_packed = torch.randn(1, total, 10240, device=device, dtype=torch.bfloat16) * 0.25
    h_ple_dense = dense_rows.scatter(h_ple_packed.squeeze(0))

    tok = _ACTIVE_ROWS.set(packed_rows)
    try:
        hp_ple = h_ple_packed.detach().clone().requires_grad_(True)
        out_ple_packed = ple(hp_ple, ids_packed, None, conv_mask=None)
        out_ple_packed[0, seg_slices[1]].float().sum().backward()
        assert float(hp_ple.grad[0, seg_slices[0]].abs().max().item()) == 0.0
        assert float(hp_ple.grad[0, seg_slices[2]].abs().max().item()) == 0.0
    finally:
        _ACTIVE_ROWS.reset(tok)

    tok = _ACTIVE_ROWS.set(dense_rows)
    try:
        out_ple_padded = ple(h_ple_dense, ids_dense, None, conv_mask=dense_mask)
    finally:
        _ACTIVE_ROWS.reset(tok)
    assert _diff_bits(out_ple_packed.detach().squeeze(0), dense_rows.pack(out_ple_padded.detach())) == 0

    # 3. 4-stream Gated Residual + Top-10 Complete MoE: 0-ULP forward & Gate-2 backward!
    with torch.device("meta"):
        gr = Qwen4ExpTextGatedResidual(cfg)
        moe = Qwen4ExpTextSparseMoeBlock(cfg)
    gr = gr.to_empty(device=device).to(dtype=torch.bfloat16)
    moe = moe.to_empty(device=device).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for p in gr.parameters():
            p.normal_(0.0, 0.03)
        gr.hc_norm.weight.uniform_(-0.05, 0.05)
        for p in moe.parameters():
            p.normal_(0.0, 0.02)
    install_qwen38_gated_residual_hf_forward(gr, strict=False)
    install_qwen38_moe_hf_forward(moe, max_tokens=4096, strict=False)

    dy_hc = torch.randn(total, 10240, device=device, dtype=torch.bfloat16) * 0.1
    gr.zero_grad(set_to_none=True)
    moe.zero_grad(set_to_none=True)
    hp_m = h_ple_packed.detach().clone().requires_grad_(True)
    tok = _ACTIVE_ROWS.set(packed_rows)
    try:
        hs_p, hyp_p, inj_p = gr(hp_m)
        moe_p = moe(hs_p)
        res_p = hyp_p + (moe_p.unsqueeze(-2) * inj_p.unsqueeze(-1)).flatten(-2)
    finally:
        _ACTIVE_ROWS.reset(tok)
    (res_p.squeeze(0).float() * dy_hc.float()).sum().backward()
    dx_moe_p = hp_m.grad.detach().squeeze(0).clone()

    gr.zero_grad(set_to_none=True)
    moe.zero_grad(set_to_none=True)
    hd_m = h_ple_dense.detach().clone().requires_grad_(True)
    tok = _ACTIVE_ROWS.set(dense_rows)
    try:
        hs_d, hyp_d, inj_d = gr(hd_m)
        moe_d = moe(hs_d)
        res_d = hyp_d + (moe_d.unsqueeze(-2) * inj_d.unsqueeze(-1)).flatten(-2)
    finally:
        _ACTIVE_ROWS.reset(tok)
    assert _diff_bits(res_p.detach().squeeze(0), dense_rows.pack(res_d.detach())) == 0
    (res_d.float() * dense_rows.scatter(dy_hc).float()).sum().backward()
    dx_moe_d = dense_rows.pack(hd_m.grad.detach())
    assert _cos_sim(dx_moe_p, dx_moe_d) > 0.9995
    assert _rel_l2(dx_moe_p, dx_moe_d) < 5e-3


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_qwen4_only
def test_qwen38_full_decoder_fsdp2_and_selective_checkpoint_packing():
    """Verify 4-layer Qwen4Exp + PLE + chunked head + FSDP2 + selective checkpointing (>=2048)."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import DTensor
    from transformers import Qwen4ExpForCausalLM
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRotaryEmbedding,
    )

    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _gdn_right_padded_lengths,
        install_qwen38_attention_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
        ScoringRequest,
        install_chunked_output,
    )
    from invariant_kernel.integrations.verl.qwen3_8.fsdp import freeze_parameters
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
        install_qwen38_gated_residual_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import (
        install_qwen38_invariant_logprobs,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
        install_qwen38_moe_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.ple import (
        install_qwen38_ple_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
        enable_qsa_gradient_checkpointing,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import (
        install_row_metadata,
        prepare_rows,
    )
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    _enable_vllm_batch_invariant()
    install_qwen38_invariant_logprobs(strict=False)
    device = torch.device("cuda")
    torch.manual_seed(3813)

    cfg = _make_qwen38_text_config(
        num_hidden_layers=3,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ],
        ple_layer_ids=[2],
        ngram_vocab_size_base=512,
        make_ngram_vocab_size_divisible_by=64,
    )
    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(cfg)
    model = model.to_empty(device=device).to(dtype=torch.bfloat16)
    model.model.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=cfg).to(device=device)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                param.data = torch.empty_like(param, dtype=torch.float32).uniform_(-3.0, -0.5)
            elif name.endswith("linear_attn.dt_bias"):
                param.zero_()
            elif ".ple.conv1d." in name:
                param.normal_(0.0, 0.05)
            elif "norm.weight" in name or "layernorm.weight" in name:
                param.uniform_(-0.05, 0.05)
            else:
                param.normal_(0.0, 0.02)

    # Keep PLE ngram table on CPU BF16 just like production Qwen3.8 FSDP2.
    ngram_mod = model.model.layers[1].ple.ple_embedding
    model._init_weights(ngram_mod)
    ngram_mod.ngram_embedding = ngram_mod.ngram_embedding.to(device="cpu", dtype=torch.bfloat16)

    def _install_all(m: Qwen4ExpForCausalLM) -> None:
        install_qwen38_attention_hf_forward(m, strict=False)
        install_qwen38_gated_residual_hf_forward(m, strict=False)
        install_qwen38_moe_hf_forward(m, max_tokens=8192, strict=False)
        install_qwen38_ple_hf_forward(m, strict=True)
        install_row_metadata(m.model, validator=_gdn_right_padded_lengths, compact_masks=True)
        install_chunked_output(m)
        freeze_parameters(m)

    _install_all(model)

    # Total = 37 + 2060 + 129 = 2226 >= 2048 -> triggers QSA selective checkpoint MUST_SAVE!
    lengths = [37, 2060, 129]
    total = sum(lengths)
    max_len = max(lengths)
    batch = len(lengths)
    eos_id = int(cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id)

    seq_ids = [torch.randint(10, 50000, (L,), device=device) for L in lengths]
    for s in seq_ids:
        s[s == eos_id] = 99
    seq_pos = [torch.arange(L, device=device, dtype=torch.long) for L in lengths]
    seq_temps = [0.7, 1.0, 1.25]

    packed_ids = torch.cat(seq_ids).unsqueeze(0)
    packed_pos = torch.cat(seq_pos).unsqueeze(0)
    packed_labels = torch.randint(10, 50000, (total,), device=device)
    packed_temps = torch.cat(
        [torch.full((L,), t, device=device, dtype=torch.float32) for L, t in zip(lengths, seq_temps, strict=True)]
    )

    dense_ids = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    dense_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    dense_pos = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for r, (L, ids_s, pos_s) in enumerate(zip(lengths, seq_ids, seq_pos, strict=True)):
        dense_ids[r, :L] = ids_s
        dense_mask[r, :L] = 1
        dense_pos[r, :L] = pos_s
    dense_rows = prepare_rows(
        dense_mask, batch, max_len, device, validator=_gdn_right_padded_lengths, position_ids=dense_pos
    )

    vocab_mask = torch.zeros(248320, dtype=torch.bool, device=device)
    vocab_mask[248077:] = True
    vocab_mask[[248056, 248057]] = True

    req_packed = ScoringRequest(
        indices=torch.arange(total, device=device, dtype=torch.long),
        labels=packed_labels,
        temperatures=fp32_bits(packed_temps),
        vocabulary_mask=vocab_mask,
        calculate_entropy=True,
        chunk_size=512,
    )
    req_padded = ScoringRequest(
        indices=dense_rows.indices,
        labels=packed_labels,
        temperatures=fp32_bits(packed_temps),
        vocabulary_mask=vocab_mask,
        calculate_entropy=True,
        chunk_size=512,
    )

    with torch.inference_mode():
        hid_packed = model.model(
            input_ids=packed_ids, attention_mask=None, position_ids=packed_pos, use_cache=False
        ).last_hidden_state.squeeze(0)
        hid_padded = model.model(
            input_ids=dense_ids, attention_mask=dense_mask, position_ids=dense_pos, use_cache=False
        ).last_hidden_state
        assert _diff_bits(hid_packed, dense_rows.pack(hid_padded)) == 0
        del hid_packed, hid_padded

        scores_packed = {
            k: v.detach().clone()
            for k, v in model(
                input_ids=packed_ids, attention_mask=None, position_ids=packed_pos,
                use_cache=False, _qwen38_scoring=req_packed,
            )["qwen38_scores"].items()
        }
        scores_padded = {
            k: v.detach().clone()
            for k, v in model(
                input_ids=dense_ids, attention_mask=dense_mask, position_ids=dense_pos,
                use_cache=False, _qwen38_scoring=req_padded,
            )["qwen38_scores"].items()
        }
        assert _diff_bits(scores_packed["log_probs"], scores_padded["log_probs"]) == 0
        assert _diff_bits(scores_packed["entropy"], scores_padded["entropy"]) == 0

    # Convert model in place to FP32 master weights for FSDP2 (avoids holding two 17B models on GPU).
    fsdp_model = model
    del model
    with torch.no_grad():
        for name, p in fsdp_model.named_parameters():
            if p.device.type == "cuda" and ".ple." not in name:
                p.data = p.data.to(torch.float32)
    enable_qsa_gradient_checkpointing(fsdp_model)
    torch.cuda.empty_cache()

    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (1,))
        child_mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, output_dtype=torch.bfloat16
        )
        root_mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, output_dtype=None
        )
        cpu_ngram_param = fsdp_model.model.layers[1].ple.ple_embedding.ngram_embedding.weight
        from invariant_kernel.integrations.verl._common import (
            native_fp32_param_groups,
        )

        a_logs = [
            p for n, p in fsdp_model.named_parameters() if n.endswith("linear_attn.A_log")
        ]
        with native_fp32_param_groups(a_logs):
            for layer in fsdp_model.model.layers:
                ignored = {cpu_ngram_param} if any(p is cpu_ngram_param for p in layer.parameters()) else set()
                fully_shard(
                    layer, mesh=mesh, mp_policy=child_mp, reshard_after_forward=True, ignored_params=ignored
                )
            fully_shard(fsdp_model.lm_head, mesh=mesh, mp_policy=root_mp, reshard_after_forward=True)
            fully_shard(
                fsdp_model, mesh=mesh, mp_policy=root_mp, reshard_after_forward=True, ignored_params={cpu_ngram_param}
            )

        loss_weights = torch.randn(total, device=device, dtype=torch.float32)

        fsdp_model.zero_grad(set_to_none=True)
        fsdp_scores_packed = fsdp_model(
            input_ids=packed_ids, attention_mask=None, position_ids=packed_pos,
            use_cache=False, _qwen38_scoring=req_packed,
        )["qwen38_scores"]
        assert _diff_bits(fsdp_scores_packed["log_probs"].detach(), scores_packed["log_probs"]) == 0
        (fsdp_scores_packed["log_probs"] * loss_weights - 0.01 * fsdp_scores_packed["entropy"]).sum().backward()
        del fsdp_scores_packed
        # Offload packed reference gradients to CPU so two 68 GiB FP32 grad copies never coexist on GPU.
        grads_fsdp_packed = {
            n: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().cpu()
            for n, p in fsdp_model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        fsdp_model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        fsdp_scores_padded = fsdp_model(
            input_ids=dense_ids, attention_mask=dense_mask, position_ids=dense_pos,
            use_cache=False, _qwen38_scoring=req_padded,
        )["qwen38_scores"]
        assert _diff_bits(fsdp_scores_padded["log_probs"].detach(), scores_padded["log_probs"]) == 0
        (fsdp_scores_padded["log_probs"] * loss_weights - 0.01 * fsdp_scores_padded["entropy"]).sum().backward()
        del fsdp_scores_padded

        differentiated_params = [
            (n, p)
            for n, p in fsdp_model.named_parameters()
            if p.requires_grad and ".self_attn.indexer." not in n
        ]
        indexer_params = [
            (n, p)
            for n, p in fsdp_model.named_parameters()
            if p.requires_grad and ".self_attn.indexer." in n
        ]
        assert len(indexer_params) == 3
        assert all(p.grad is None for _, p in indexer_params)
        assert len(grads_fsdp_packed) == len(differentiated_params)
        # Padding token id 0 never appears in seq_ids ([10, 50000)); verify zero pad gradient leak!
        assert float(grads_fsdp_packed["model.embed_tokens.weight"][0].abs().max().item()) == 0.0
        pad_emb_grad = fsdp_model.model.embed_tokens.weight.grad
        pad_emb_grad_full = (
            pad_emb_grad.full_tensor() if isinstance(pad_emb_grad, DTensor) else pad_emb_grad
        )
        assert float(pad_emb_grad_full[0].abs().max().item()) == 0.0

        for name, p in differentiated_params:
            assert p.grad is not None, name
            gp = grads_fsdp_packed[name]
            gd = (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().cpu()
            assert torch.isfinite(gp).all() and torch.isfinite(gd).all(), name
            assert _cos_sim(gp, gd) > 0.999, f"{name}: cos={_cos_sim(gp, gd)}"
            assert _rel_l2(gp, gd) < 2e-2, f"{name}: rel_l2={_rel_l2(gp, gd)}"
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()
