# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts and SM100 GPU 0-ULP / Gate 2 tests for Qwen3.5-MoE VeOmni integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import tomllib
import types

import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
VEOMNI_PINNED_REV = "3660a3249d6796d1e7577b424198b059c5cbc69d"

_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (10, 0)
_REQUIRE_SM100 = pytest.mark.skipif(
    not _HAS_SM100,
    reason="Qwen3.5 VeOmni GPU verification requires SM100/B200 CUDA",
)


from _shared.numerics import diff_bits as _diff_bits
from _shared.numerics import cos_sim as _cos_sim
from _shared.numerics import rel_l2 as _rel_l2

# ===========================================================================
# 1. CPU Contract Tests (always run under `pytest --contract`, zero skips)
# ===========================================================================


def test_veomni_pin_locked_in_pyproject_lock_and_provenance() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    provenance = tomllib.loads(
        (REPO_ROOT / "provenance" / "sources.toml").read_text(encoding="utf-8")
    )
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))

    veomni_extra = pyproject["project"]["optional-dependencies"]["veomni"]
    assert "veomni==0.1.12" in veomni_extra
    assert pyproject["tool"]["uv"]["sources"]["veomni"]["rev"] == VEOMNI_PINNED_REV
    assert (
        pyproject["tool"]["uv"]["sources"]["veomni"]["git"]
        == "https://github.com/ByteDance-Seed/VeOmni.git"
    )
    assert "datasets==4.0.0" in pyproject["tool"]["uv"]["override-dependencies"]

    assert provenance["upstream"]["veomni"]["revision"] == VEOMNI_PINNED_REV
    assert (
        provenance["upstream"]["veomni"]["repository"]
        == "https://github.com/ByteDance-Seed/VeOmni.git"
    )
    assert provenance["environment"]["veomni_revision"] == VEOMNI_PINNED_REV

    by_name = {pkg["name"]: pkg for pkg in lock["package"]}
    assert "veomni" in by_name
    assert VEOMNI_PINNED_REV in by_name["veomni"]["source"]["git"]
    for pkg_name, expected_ver in (
        ("torch", "2.13.0"),
        ("transformers", "5.19.0"),
        ("vllm", "0.32.0"),
        ("verl", "0.9.1"),
        ("nvidia-cutlass-dsl", "4.7.1"),
        ("quack-kernels", "0.6.5"),
        ("flash-attn-4", "4.0.0b39"),
        ("datasets", "4.0.0"),
    ):
        assert by_name[pkg_name]["version"] == expected_ver, pkg_name


def test_veomni_verl_compat_shim_aliases_relocated_symbols(monkeypatch) -> None:
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat

    fake_veomni = types.ModuleType("veomni")
    fake_models = types.ModuleType("veomni.models")
    fake_ckpt = types.ModuleType("veomni.models.checkpoint")
    sentinel_converter = object()
    fake_ckpt.get_checkpoint_tensor_converter = sentinel_converter
    fake_dist = types.ModuleType("veomni.distributed")
    fake_ps = types.ModuleType("veomni.distributed.parallel_state")
    sentinel_init = lambda **kw: kw
    fake_ps._init_parallel_state = sentinel_init

    prev_loading = sys.modules.get("veomni.models.checkpoint_tensor_loading")
    monkeypatch.delitem(sys.modules, "veomni.models.checkpoint_tensor_loading", raising=False)
    for mod_name, mod in (
        ("veomni", fake_veomni),
        ("veomni.models", fake_models),
        ("veomni.models.checkpoint", fake_ckpt),
        ("veomni.distributed", fake_dist),
        ("veomni.distributed.parallel_state", fake_ps),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    # Prevent importing real verl during isolated unit test.
    monkeypatch.setitem(sys.modules, "verl", types.ModuleType("verl"))
    monkeypatch.setitem(sys.modules, "verl.workers", types.ModuleType("verl.workers"))
    fake_engine = types.ModuleType("verl.workers.engine")
    fake_engine.EngineRegistry = SimpleNamespace(
        _engines={"language_model": {"veomni": {"cuda": object()}}}
    )
    monkeypatch.setitem(sys.modules, "verl.workers.engine", fake_engine)

    try:
        status = install_veomni_verl_compat()
        assert status["checkpoint_tensor_loading_aliased"] is True
        assert status["init_parallel_state_aliased"] is True
        assert status["verl_engine_registered"] is True
        assert (
            sys.modules["veomni.models.checkpoint_tensor_loading"].get_checkpoint_tensor_converter
            is sentinel_converter
        )
        assert fake_ps.init_parallel_state is sentinel_init
    finally:
        if prev_loading is None:
            sys.modules.pop("veomni.models.checkpoint_tensor_loading", None)
        else:
            sys.modules["veomni.models.checkpoint_tensor_loading"] = prev_loading


def test_veomni_position_id_normalization_and_cu_seqlens_validation() -> None:
    from invariant_kernel.integrations.veomni._common import (
        normalize_veomni_position_ids,
        validate_explicit_cu_seqlens,
    )

    pos_2d = torch.tensor([[0, 1, 2, 0, 1]])
    assert torch.equal(normalize_veomni_position_ids(pos_2d), pos_2d)

    pos_3d_verl = torch.stack([pos_2d, pos_2d * 2, pos_2d * 3], dim=0)
    assert torch.equal(normalize_veomni_position_ids(pos_3d_verl), pos_2d)

    pos_4d = torch.stack([pos_2d, pos_2d, pos_2d, pos_2d], dim=0)
    assert torch.equal(normalize_veomni_position_ids(pos_4d), pos_2d)

    pos_veomni_collated = pos_3d_verl.transpose(0, 1)  # (B=1, 3, T=5)
    assert torch.equal(normalize_veomni_position_ids(pos_veomni_collated), pos_2d)

    cu_expected = torch.tensor([0, 3, 5], dtype=torch.int32)
    validate_explicit_cu_seqlens(torch.tensor([0, 3, 5], dtype=torch.int64), cu_expected)
    with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
        validate_explicit_cu_seqlens(torch.tensor([0, 2, 5], dtype=torch.int32), cu_expected)


def test_veomni_engine_config_validation_fails_closed() -> None:
    from invariant_kernel.integrations.veomni.qwen3_5 import _validate_veomni_engine_config

    def _mk_engine(**overrides):
        ec = SimpleNamespace(
            expert_parallel_size=overrides.get("expert_parallel_size", 1),
            fsdp_size=overrides.get("fsdp_size", 8),
            ulysses_parallel_size=overrides.get("ulysses_parallel_size", 1),
            use_fused_kernels=overrides.get("use_fused_kernels", False),
            pad_to_length=overrides.get("pad_to_length", False),
            router_replay=SimpleNamespace(mode=overrides.get("rr_mode", "disabled")),
        )
        mc = SimpleNamespace(
            use_fused_kernels=overrides.get("model_use_fused_kernels", False),
            use_liger=overrides.get("use_liger", False),
        )
        return SimpleNamespace(engine_config=ec, model_config=mc)

    for ep in (1, 2, 4, 8):
        _validate_veomni_engine_config(_mk_engine(expert_parallel_size=ep, fsdp_size=8))

    for kwargs, pattern in (
        ({"expert_parallel_size": 0}, "expert_parallel_size >= 1"),
        ({"expert_parallel_size": 3}, "divide num_experts=256"),
        ({"expert_parallel_size": 8, "fsdp_size": 4}, "divisible by expert_parallel_size"),
        ({"ulysses_parallel_size": 2}, "Ulysses sequence parallelism"),
        ({"use_fused_kernels": True}, "use_fused_kernels=false"),
        ({"model_use_fused_kernels": True}, "use_fused_kernels=false"),
        ({"use_liger": True}, "use_liger=false"),
        ({"pad_to_length": True}, "pad_to_length=false"),
        ({"rr_mode": "R2"}, "router_replay.mode='disabled'"),
    ):
        with pytest.raises(RuntimeError, match=pattern):
            _validate_veomni_engine_config(_mk_engine(**kwargs))


def test_veomni_operator_binding_and_guards_cpu(monkeypatch) -> None:
    from invariant_kernel.integrations.veomni import qwen3_5 as veomni_q35
    from invariant_kernel.integrations.transformers.qwen3_5 import row_metadata
    from invariant_kernel.kernels.qwen35 import moe_cute

    monkeypatch.setattr(moe_cute, "qwen35_require_cute_api", lambda: None)

    class Qwen3_5MoeRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(dim))
            self.eps = 1e-6

        def forward(self, x):
            return x

    class Qwen3_5MoeRMSNormGated(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.variance_epsilon = 1e-6

        def forward(self, x, gate=None):
            return x

    class FakeGDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.A_log = nn.Parameter(torch.zeros(32, dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.zeros(32))
            self.in_proj_qkv = nn.Linear(2048, 8192, bias=False)
            self.in_proj_z = nn.Linear(2048, 4096, bias=False)
            self.in_proj_b = nn.Linear(2048, 32, bias=False)
            self.in_proj_a = nn.Linear(2048, 32, bias=False)
            self.out_proj = nn.Linear(4096, 2048, bias=False)
            self.norm = Qwen3_5MoeRMSNormGated(128)

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    class FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(2048, 8192, bias=False)
            self.k_proj = nn.Linear(2048, 512, bias=False)
            self.v_proj = nn.Linear(2048, 512, bias=False)
            self.o_proj = nn.Linear(4096, 2048, bias=False)
            self.q_norm = Qwen3_5MoeRMSNorm(256)
            self.k_norm = Qwen3_5MoeRMSNorm(256)

        def forward(self, hidden_states, **kwargs):
            return hidden_states, None

    class FakeMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_expert = nn.Module()
            self.shared_expert.gate_proj = nn.Linear(2048, 512, bias=False)
            self.shared_expert.up_proj = nn.Linear(2048, 512, bias=False)
            self.shared_expert.down_proj = nn.Linear(512, 2048, bias=False)
            self.shared_expert_gate = nn.Linear(2048, 1, bias=False)

        def forward(self, hidden_states):
            return hidden_states, None

    seen_cu: list[list[int]] = []
    seen_rows_in_gdn: list[list[int]] = []

    class FakeVeOmniDecoderLayer(nn.Module):
        def __init__(self, block_type: str):
            super().__init__()
            self.block_type = block_type  # VeOmni uses block_type, not layer_type!
            if block_type == "linear_attention":
                self.linear_attn = FakeGDN()
            else:
                self.self_attn = FakeAttn()
            self.mlp = FakeMoE()
            self.input_layernorm = Qwen3_5MoeRMSNorm(2048)
            self.post_attention_layernorm = Qwen3_5MoeRMSNorm(2048)

        def forward(self, hidden_states, attention_mask=None, **kwargs):
            # Mirror VeOmni's assertion and explicit linear_attn call dropping **kwargs.
            cu = kwargs.get("cu_seq_lens_q")
            assert cu is not None
            seen_cu.append(cu.tolist())
            if self.block_type == "linear_attention":
                rows = row_metadata.current_rows()
                assert rows is not None
                seen_rows_in_gdn.append(rows.cu_seqlens.tolist())
            return hidden_states

    class FakeTextModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                [FakeVeOmniDecoderLayer("linear_attention"), FakeVeOmniDecoderLayer("full_attention")]
            )
            self.norm = Qwen3_5MoeRMSNorm(2048)
            self.config = SimpleNamespace(use_cache=True)

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, **kwargs):
            # Must receive precomputed dict mask to skip VeOmni O(T^2) mask build.
            assert isinstance(attention_mask, dict)
            h = inputs_embeds
            for layer in self.layers:
                h = layer(h, attention_mask=attention_mask[layer.block_type], **kwargs)
            return SimpleNamespace(last_hidden_state=h)

    class FakeVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(2), requires_grad=False)

        def dummy_forward(self):
            raise AssertionError("dummy_forward must not run when visual is frozen and text-only")

    class FakeInnerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = FakeVisual()
            self.language_model = FakeTextModel()
            self.rope_deltas = None

        def get_input_embeddings(self):
            return lambda ids: torch.zeros(*ids.shape, 2048)

        def forward(self, **kwargs):
            raise AssertionError("Original multimodal forward should be bypassed for text-only frozen ViT")

    class FakeRoot(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeInnerModel()
            self.lm_head = nn.Linear(2048, 248320, bias=False)
            self.config = SimpleNamespace(use_cache=True, text_config=self.model.language_model.config)

        def forward(self, **kwargs):
            return self.model(**kwargs)

    # Use meta device so huge synthetic weight tensors allocate 0 bytes on CPU.
    with torch.device("meta"):
        model = FakeRoot()

    # Non-FP32 A_log must fail closed.
    model.model.language_model.layers[0].linear_attn.A_log.data = (
        model.model.language_model.layers[0].linear_attn.A_log.data.to(torch.bfloat16)
    )
    with pytest.raises(RuntimeError, match="checkpoint-exact FP32 A_log"):
        veomni_q35.install_qwen35_veomni_forward(model, strict=False, install_vision=False)

    # _ensure_meta_a_log_fp32 repairs meta A_log before weight loading.
    veomni_q35._ensure_meta_a_log_fp32(model)
    census = veomni_q35.install_qwen35_veomni_forward(model, strict=False, install_vision=False)
    assert census == {
        "layers": 2,
        "gdn_layers": 1,
        "full_attention_layers": 1,
        "moe_layers": 2,
        "zero_centered_norms": 7,
        "gdn_gated_norms": 1,
        "shared_linears": 18,
        "fp32_A_log": 1,
    }
    assert model._qwen35_veomni_invariant_installed is True
    assert model.model.language_model.layers[0].linear_attn._qwen35_invariant_gdn is True
    assert model.model.language_model.layers[1].self_attn._qwen35_invariant_attention is True
    assert model.model.language_model.layers[0].mlp._qwen35_invariant_moe is True

    # Packed text-only forward skips dummy_forward and propagates cu_seqlens into GDN layer.
    x = torch.zeros(1, 5, 2048)
    pos = torch.tensor([[0, 1, 2, 0, 1]])
    out = model.model.language_model(inputs_embeds=x, position_ids=pos)
    assert out.last_hidden_state.shape == (1, 5, 2048)
    assert seen_cu == [[0, 3, 5], [0, 3, 5]]
    assert seen_rows_in_gdn == [[0, 3, 5]]

    # Auxiliary router logits must fail closed on decoder layer.
    with pytest.raises(RuntimeError, match="auxiliary router-logit loss"):
        model.model.language_model.layers[0](x, return_router_logits=True)


def test_veomni_rope_cpu_fp32_alignment_and_export_contract_cpu() -> None:
    import importlib.util

    from invariant_kernel.integrations.veomni.qwen3_5 import (
        _align_qwen35_text_rope_inv_freq_cpu_fp32,
        _patch_verl_qwen35_veomni_engine,
    )

    class _FakeRotary(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                head_dim=256,
                hidden_size=2048,
                num_attention_heads=16,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 10_000_000.0,
                    "partial_rotary_factor": 0.25,
                },
            )
            self.register_buffer("inv_freq", torch.zeros(32, dtype=torch.bfloat16), persistent=False)
            self.register_buffer(
                "original_inv_freq", torch.zeros(32, dtype=torch.bfloat16), persistent=False
            )

    fake_text = nn.Module()
    fake_text.layers = nn.ModuleList()
    fake_text.rotary_emb = _FakeRotary()
    fake_root = nn.Module()
    fake_root.model = fake_text
    _align_qwen35_text_rope_inv_freq_cpu_fp32(fake_root)
    expected_inv = 1.0 / (
        10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device="cpu") / 64)
    )
    assert fake_text.rotary_emb.inv_freq.dtype is torch.float32
    assert _diff_bits(fake_text.rotary_emb.inv_freq, expected_inv) == 0
    assert _diff_bits(fake_text.rotary_emb.original_inv_freq, expected_inv) == 0

    if importlib.util.find_spec("veomni") is not None and importlib.util.find_spec("verl") is not None:
        _patch_verl_qwen35_veomni_engine()
        from verl.workers.engine.veomni.transformer_impl import VeOmniEngine

        assert getattr(VeOmniEngine._build_model_optimizer, "_qwen35_veomni_invariant_patched", False)
        assert getattr(VeOmniEngine.get_per_tensor_param, "_qwen35_veomni_fp32_publication_patched", False)


def test_gdn_rollout_stepping_helper_routes_to_active_causal_wy_cpu(monkeypatch) -> None:
    """Shared GDN P->D stepping helper exercises active SM100 Causal-WY prefill+decode (docs/implementation/gdn.md)."""
    import importlib.util
    import inspect
    from types import ModuleType

    from _shared.loaders import load_test_module
    import invariant_kernel.kernels.gdn as gdn_pkg

    if importlib.util.find_spec("cutlass") is None:
        cwy_dec = ModuleType("invariant_kernel.kernels.gdn.causal_wy_decode")
        cwy_dec.CausalWyDecodeState = SimpleNamespace(allocate=None)
        cwy_dec.causal_wy_decode_step = None
        cwy_pre = ModuleType("invariant_kernel.kernels.gdn.causal_wy_prefill")
        cwy_pre.causal_wy_prefill_varlen = None
        monkeypatch.setitem(sys.modules, cwy_dec.__name__, cwy_dec)
        monkeypatch.setitem(sys.modules, cwy_pre.__name__, cwy_pre)
        monkeypatch.setattr(gdn_pkg, "causal_wy_decode", cwy_dec, raising=False)
        monkeypatch.setattr(gdn_pkg, "causal_wy_prefill", cwy_pre, raising=False)
    else:
        from invariant_kernel.kernels.gdn import (
            causal_wy_decode as cwy_dec,
            causal_wy_prefill as cwy_pre,
        )

    smoke_mod = load_test_module("trainer/test_model_plus1_pdf_smoke.py")
    rollout_src = inspect.getsource(_run_vllm_rollout_decode_tail_on_veomni_weights)
    assert "gdn_causal_wy_prefill_and_decode_step" in rollout_src
    assert "maybe_cute_decode_fused" not in rollout_src
    assert "chunk_boundary_states" not in rollout_src

    prefill_calls: list[tuple[int, list[int], list[int]]] = []
    decode_positions: list[int] = []

    def _fake_allocate(max_slots: int, Hk: int, Hv: int, device: torch.device, *, e_pool=None, **_kw):
        return SimpleNamespace(
            Hk=Hk,
            Hv=Hv,
            E_pool=e_pool,
            pos=torch.zeros((max_slots,), dtype=torch.int64, device=device),
        )

    def _fake_prefill_varlen(*, y, Hk, Hv, out_E, state_rows, tail_rows, tail_state, lens_host, **_kw):
        assert lens_host == [int(y.shape[0])]
        assert tail_state is not None and out_E is not None
        prefill_calls.append((int(y.shape[0]), state_rows.tolist(), tail_rows.tolist()))
        out = torch.full((int(y.shape[0]), Hv, 128), -1.0, dtype=torch.bfloat16)
        return out, out_E

    def _fake_decode_step(y_step, _a, _b, _A_log, _dt_bias, *, state, tail_rows, pos_table, advance_pos, **_kw):
        assert int(y_step.shape[0]) == 1 and advance_pos is True
        slot = int(tail_rows[0].item())
        cur_pos = int(pos_table[slot].item())
        decode_positions.append(cur_pos)
        pos_table[slot] = cur_pos + 1
        return torch.full((1, state.Hv, 128), float(cur_pos - 989), dtype=torch.bfloat16)

    monkeypatch.setattr(cwy_dec.CausalWyDecodeState, "allocate", _fake_allocate)
    monkeypatch.setattr(cwy_pre, "causal_wy_prefill_varlen", _fake_prefill_varlen)
    monkeypatch.setattr(cwy_dec, "causal_wy_decode_step", _fake_decode_step)

    seq_len, hk, hv = 1025, 16, 32
    y_all = torch.zeros((seq_len, (2 * hk + hv) * 128), dtype=torch.bfloat16)
    a_all = torch.zeros((seq_len, hv), dtype=torch.bfloat16)
    b_all = torch.zeros((seq_len, hv), dtype=torch.bfloat16)
    A_log = torch.zeros((hv,), dtype=torch.float32)
    dt_bias = torch.zeros((hv,), dtype=torch.float32)

    tail = smoke_mod.gdn_causal_wy_prefill_and_decode_step(
        y_all, a_all, b_all, A_log, dt_bias, num_k_heads=hk, num_v_heads=hv
    )
    assert prefill_calls == [(989, [2], [1])]
    assert decode_positions == list(range(989, 1025))
    assert tail.shape == (2, hv, 128)
    assert float(tail[0, 0, 0].item()) == 34.0 and float(tail[1, 0, 0].item()) == 35.0

    full = smoke_mod.gdn_causal_wy_prefill_and_decode_step(
        y_all, a_all, b_all, A_log, dt_bias, num_k_heads=hk, num_v_heads=hv, return_full=True
    )
    assert full.shape == (seq_len, hv, 128)
    assert torch.equal(full[-2:], tail)


# ===========================================================================
# 2. GPU 0 SM100 Real VeOmni Qwen3.5-MoE 0-ULP (vs HF + vLLM) & F+B Gate 2
# ===========================================================================


def _build_tiny_qwen35_config():
    from transformers import Qwen3_5MoeConfig

    return Qwen3_5MoeConfig(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        text_config={
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "output_router_logits": False,
            "router_aux_loss_coef": 0.0,
            "use_cache": False,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 2304,
        },
        tie_word_embeddings=False,
    )


def _init_deterministic_qwen35_weights(model: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                param.data = torch.empty(
                    param.shape, device=param.device, dtype=torch.float32
                ).uniform_(-2.5, -0.4)
            elif name.endswith("linear_attn.dt_bias"):
                param.data = (
                    torch.randn(param.shape, device=param.device, dtype=torch.float32) * 0.05
                ).to(param.dtype)
            elif name.endswith("norm.weight") and "linear_attn" in name:
                param.data.uniform_(0.85, 1.15)
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                param.data.uniform_(-0.08, 0.08)
            elif "conv1d" in name:
                param.data.normal_(mean=0.0, std=0.1)
            elif name.endswith("bias"):
                param.data.zero_()
            else:
                param.data.normal_(mean=0.0, std=0.02)


def _run_vllm_rollout_decode_tail_on_veomni_weights(
    veomni_model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    temps: torch.Tensor,
    vocab_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute the vLLM SM100 rollout P/D operator chain on the VeOmni model's exact weights.

    Advances the last 2 tokens (``t = N-2, N-1``, covering the ``j == 63`` Causal-WY
    inline boundary commit at ``1024`` and ``N=1025`` ``+1`` tail) through the active
    SM100 Causal-WY prefill+decode providers (docs/implementation/gdn.md) for GDN layers 0..2 and
    ``Sm100Decode`` paged FA4 for full-attention layer 3, returning
    ``(logits_d_tail, lp_d_tail)``.
    """
    from _shared.loaders import load_test_module
    from invariant_kernel.integrations.transformers.moe_ops import canonical_qwen_moe
    from invariant_kernel.integrations.transformers.qwen3_5.native_backward import (
        gdn_native_conv_fla_backward,
    )
    from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config
    from invariant_kernel.kernels.qwen35.linear import qwen35_bf16_linear_forward
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_gdn_gated_rms_norm_forward,
        qwen35_text_rope_forward,
        qwen35_zero_centered_rms_norm_forward,
    )

    smoke_mod = load_test_module("trainer/test_model_plus1_pdf_smoke.py")
    device = input_ids.device
    seq_len = input_ids.shape[1]
    assert seq_len == 1025
    text = veomni_model.model.language_model

    with torch.no_grad():
        h = text.embed_tokens(input_ids).squeeze(0)  # [N, 2048]
        # Compute vLLM's exact CPU-FP32 inv_freq + positioned RoPE independently of VeOmni's rotary_emb.
        rope_cfg = text.config.rope_parameters
        rotary_dim = int(text.config.head_dim * rope_cfg.get("partial_rotary_factor", 1.0))
        vllm_inv_freq = (
            1.0
            / (
                float(rope_cfg["rope_theta"])
                ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cpu") / rotary_dim)
            )
        ).to(device=device)
        pos_f32 = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos_f32, vllm_inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_all = emb.cos().to(torch.bfloat16).contiguous()
        sin_all = emb.sin().to(torch.bfloat16).contiguous()
        cu_full = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

        for layer in text.layers:
            residual = h
            normed = qwen35_zero_centered_rms_norm_forward(
                h, layer.input_layernorm.weight.to(torch.bfloat16), layer.input_layernorm.eps
            )
            if layer.block_type == "linear_attention":
                gdn = layer.linear_attn
                qkv_all = qwen35_bf16_linear_forward(normed, gdn.in_proj_qkv.weight.to(torch.bfloat16))
                z_all = qwen35_bf16_linear_forward(normed, gdn.in_proj_z.weight.to(torch.bfloat16)).view(seq_len, 32, 128)
                b_all = qwen35_bf16_linear_forward(normed, gdn.in_proj_b.weight.to(torch.bfloat16))
                a_all = qwen35_bf16_linear_forward(normed, gdn.in_proj_a.weight.to(torch.bfloat16))
                mixed = gdn_native_conv_fla_backward(
                    qkv_all,
                    gdn.conv1d.weight.squeeze(1).to(torch.bfloat16).contiguous(),
                    getattr(gdn.conv1d, "bias", None),
                    cu_seqlens=cu_full,
                    activation=gdn.activation,
                )
                core = smoke_mod.gdn_causal_wy_prefill_and_decode_step(
                    mixed,
                    a_all,
                    b_all,
                    gdn.A_log,
                    gdn.dt_bias,
                    num_k_heads=16,
                    num_v_heads=32,
                    return_full=True,
                )
                normed_core = qwen35_gdn_gated_rms_norm_forward(
                    core, z_all, gdn.norm.weight.to(torch.bfloat16), gdn.norm.variance_epsilon
                ).view(seq_len, 4096)
                attn_out = qwen35_bf16_linear_forward(
                    normed_core, gdn.out_proj.weight.to(torch.bfloat16)
                )
            else:
                attn = layer.self_attn
                proj = qwen35_bf16_linear_forward(normed, attn.q_proj.weight.to(torch.bfloat16)).view(seq_len, 16, 512)
                q, gate = proj.chunk(2, dim=-1)
                k = qwen35_bf16_linear_forward(normed, attn.k_proj.weight.to(torch.bfloat16)).view(seq_len, 2, 256)
                v = qwen35_bf16_linear_forward(normed, attn.v_proj.weight.to(torch.bfloat16)).view(seq_len, 2, 256)
                q = qwen35_zero_centered_rms_norm_forward(q.contiguous(), attn.q_norm.weight.to(torch.bfloat16), attn.q_norm.eps)
                k = qwen35_zero_centered_rms_norm_forward(k.contiguous(), attn.k_norm.weight.to(torch.bfloat16), attn.k_norm.eps)
                q, k = qwen35_text_rope_forward(q, k, cos_all, sin_all)

                k_cache, v_cache, block_table, phys_cap = smoke_mod._alloc_scrambled_kv_cache(
                    seq_len, 64, 2, 256, device=device, seed=351025, nan_k_tail=True
                )
                smoke_mod._scatter_kv_range(k_cache, v_cache, block_table[0], k, v, 0, seq_len, 64)

                # Paged prefill on [0:1023] + SM100 paged decode on t=1023, 1024!
                prefill_len = seq_len - 2
                sq_p = torch.tensor([prefill_len], dtype=torch.int32, device=device)
                out_p, _ = Attention(
                    q[:prefill_len].unsqueeze(0),
                    k_cache,
                    v_cache,
                    gate=gate[:prefill_len].unsqueeze(0).contiguous(),
                    config=Config(),
                    page_table=block_table,
                    seqused_q=sq_p,
                    seqused_k=sq_p,
                    kv_capacity=phys_cap,
                ).run()
                d_outs = []
                for t in (seq_len - 2, seq_len - 1):
                    plan_d = Attention(
                        q[t : t + 1].unsqueeze(0),
                        k_cache,
                        v_cache,
                        gate=gate[t : t + 1].unsqueeze(0).contiguous(),
                        config=Config(),
                        page_table=block_table,
                        seqused_q=torch.tensor([1], dtype=torch.int32, device=device),
                        seqused_k=torch.tensor([t + 1], dtype=torch.int32, device=device),
                        kv_capacity=phys_cap,
                    )
                    assert plan_d._sm100_decode is True
                    od, _ = plan_d.run()
                    d_outs.append(od.squeeze(0))
                attended = torch.cat([out_p.squeeze(0), *d_outs], dim=0)
                attn_out = qwen35_bf16_linear_forward(
                    attended.reshape(seq_len, 4096), attn.o_proj.weight.to(torch.bfloat16)
                )

            h = residual + attn_out
            residual = h
            normed2 = qwen35_zero_centered_rms_norm_forward(
                h, layer.post_attention_layernorm.weight.to(torch.bfloat16), layer.post_attention_layernorm.eps
            )
            mlp = layer.mlp
            moe_out, *_ = canonical_qwen_moe(
                normed2,
                mlp.gate.weight.to(torch.bfloat16),
                mlp.experts.gate_up_proj.to(torch.bfloat16),
                mlp.experts.down_proj.to(torch.bfloat16),
                mlp.shared_expert.gate_proj.weight.to(torch.bfloat16),
                mlp.shared_expert.up_proj.weight.to(torch.bfloat16),
                mlp.shared_expert.down_proj.weight.to(torch.bfloat16),
                mlp.shared_expert_gate.weight.to(torch.bfloat16),
                35,
                0,
                4096,
            )
            h = residual + moe_out

        hn = qwen35_zero_centered_rms_norm_forward(
            h, text.norm.weight.to(torch.bfloat16), text.norm.eps
        )
        tail_logits = qwen35_bf16_linear_forward(
            hn[-2:], veomni_model.lm_head.weight.to(torch.bfloat16)
        )
        masked_tail = tail_logits.masked_fill(vocab_mask, float("-inf"))
        scaled_tail = masked_tail.to(torch.float32, copy=True).div_(temps[-2:].float().unsqueeze(-1))
        tail_lp = qwen35_selected_logprobs(scaled_tail, labels[-2:])
        return tail_logits, tail_lp


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_REQUIRE_SM100
def test_veomni_qwen35_tiny_conditional_gen_0ulp_and_fb_gate2(monkeypatch) -> None:
    """Real VeOmni Qwen3_5MoeForConditionalGeneration vs HF & vLLM: 0-ULP forward + Gate 2 F+B."""
    pytest.importorskip("veomni")
    pytest.importorskip("transformers")
    pytest.importorskip("verl")

    from transformers import Qwen3_5MoeForConditionalGeneration as HFQwen3_5MoeForConditionalGeneration

    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from invariant_kernel.integrations.veomni.qwen3_5 import (
        build_qwen35_veomni_eager_ops_config,
        install_qwen35_veomni_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import ScoringRequest
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        install_qwen35_hf_forward,
        preserve_qwen35_a_log_across_module_to,
    )
    from invariant_kernel.integrations.verl.qwen3_5.patches.output_policy import (
        _patch_verl_qwen35_output_policy,
    )
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    # 1. Verify VeRL 0.9.1 <-> VeOmni 0.1.12 compat bridge registers VeOmniEngineWithLMHead.
    compat_status = install_veomni_verl_compat()
    assert compat_status["verl_engine_registered"] is True
    from veomni.models.auto import build_foundation_model
    from veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForConditionalGeneration as VeOmniQwen3_5MoeForConditionalGeneration,
    )
    from verl.workers.engine.veomni.transformer_impl import VeOmniEngineWithLMHead

    device = torch.device("cuda")
    cfg_veomni = _build_tiny_qwen35_config()
    cfg_hf = _build_tiny_qwen35_config()

    # 2. Construct Qwen3_5MoeForConditionalGeneration via VeOmni build_foundation_model.
    veomni_model = build_foundation_model(
        config_path=cfg_veomni,
        weights_path=None,
        torch_dtype="bfloat16",
        attn_implementation="sdpa",
        ops_implementation=build_qwen35_veomni_eager_ops_config(),
        init_device="cuda",
    )
    assert isinstance(veomni_model, VeOmniQwen3_5MoeForConditionalGeneration)
    _init_deterministic_qwen35_weights(veomni_model, seed=3502026)
    veomni_model.model.visual.requires_grad_(False)

    # Build weight-matched official HF model for exact 0-ULP & Gate 2 comparison.
    # Preserve FP32 A_log and CPU-FP32 rotary inv_freq across `.to(bfloat16)`,
    # matching production `load_qwen35_hf_forward_model` / VeRL loading.
    hf_model = HFQwen3_5MoeForConditionalGeneration(cfg_hf)
    preserve_qwen35_a_log_across_module_to(hf_model)
    hf_model = hf_model.to(device=device, dtype=torch.bfloat16)
    missing, unexpected = hf_model.load_state_dict(veomni_model.state_dict(), strict=True)
    assert not missing and not unexpected
    hf_model.model.visual.requires_grad_(False)
    # transformers==5.19.0 renamed Qwen3_5MoeDecoderLayer.layer_type -> block_type;
    # expose layer_type on the HF fixture so install_qwen35_hf_forward binds all 4 layers.
    for layer in hf_model.model.language_model.layers:
        if not hasattr(layer, "layer_type") and hasattr(layer, "block_type"):
            layer.layer_type = layer.block_type

    census_veomni = install_qwen35_veomni_forward(
        veomni_model, strict=False, install_vision=False
    )
    census_hf = install_qwen35_hf_forward(hf_model, strict=False)
    assert (
        _diff_bits(
            veomni_model.model.language_model.rotary_emb.inv_freq,
            hf_model.model.language_model.rotary_emb.inv_freq,
        )
        == 0
    )
    assert census_veomni == census_hf
    assert census_veomni["layers"] == 4
    assert census_veomni["gdn_layers"] == 3
    assert census_veomni["full_attention_layers"] == 1
    assert census_veomni["moe_layers"] == 4
    assert census_veomni["fp32_A_log"] == 3

    vocab_mask = torch.zeros(248320, dtype=torch.bool, device=device)
    vocab_mask[248077:] = True
    vocab_mask[[248056, 248057]] = True

    def _scoring_req(indices, labels, temps):
        return ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=fp32_bits(temps),
            vocabulary_mask=vocab_mask,
            calculate_entropy=False,
            calculate_sum_pi_squared=False,
            chunk_size=1024,
        )

    # -----------------------------------------------------------------------
    # Check A: Non-aligned N=1025 single sequence — 0-ULP across VeOmni, HF, and vLLM P/D!
    # -----------------------------------------------------------------------
    torch.manual_seed(1025)
    ids_1025 = torch.randint(10, 240000, (1, 1025), device=device, dtype=torch.long)
    pos_1025 = torch.arange(1025, device=device, dtype=torch.long).unsqueeze(0)
    labels_1025 = torch.roll(ids_1025.squeeze(0), shifts=-1, dims=0)
    temps_1025 = torch.full((1025,), 0.85, device=device, dtype=torch.float32)
    req_1025 = _scoring_req(torch.arange(1025, device=device), labels_1025, temps_1025)

    with torch.inference_mode():
        veomni_out_1025 = veomni_model(input_ids=ids_1025, position_ids=pos_1025)
        hf_out_1025 = hf_model(input_ids=ids_1025, position_ids=pos_1025)
        assert _diff_bits(veomni_out_1025.logits, hf_out_1025.logits) == 0

        veomni_lp_1025 = veomni_model(
            input_ids=ids_1025, position_ids=pos_1025, _qwen35_scoring=req_1025
        )["qwen35_scores"]["log_probs"]
        hf_lp_1025 = hf_model(
            input_ids=ids_1025, position_ids=pos_1025, _qwen35_scoring=req_1025
        )["qwen35_scores"]["log_probs"]
        assert _diff_bits(veomni_lp_1025, hf_lp_1025) == 0

        # vLLM P+D paged decode tail (t=1023, 1024) on the exact VeOmni model weights!
        vllm_tail_logits, vllm_tail_lp = _run_vllm_rollout_decode_tail_on_veomni_weights(
            veomni_model, ids_1025, labels_1025, temps_1025, vocab_mask
        )
        assert _diff_bits(veomni_out_1025.logits[0, -2:], vllm_tail_logits) == 0
        assert _diff_bits(veomni_lp_1025[-2:], vllm_tail_lp) == 0

    del veomni_out_1025, hf_out_1025
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Check B: use_remove_padding=True packed [37, 128, 1025] (total=1190 > chunk=1024)
    #          through VeOmniEngineWithLMHead.prepare_model_inputs / prepare_model_outputs!
    # -----------------------------------------------------------------------
    _patch_verl_qwen35_output_policy()
    lengths = [37, 128, 1025]
    seg_slices = [slice(0, 37), slice(37, 165), slice(165, 1190)]
    seq_ids = [torch.randint(10, 240000, (L,), device=device, dtype=torch.long) for L in lengths]
    seq_pos = [torch.arange(L, device=device, dtype=torch.long) for L in lengths]
    seq_temps = [0.7, 1.0, 1.25]

    class _Tok:
        def __len__(self):
            return 248077

    # Instantiate a lightweight VeOmniEngineWithLMHead harness (no dist init needed).
    fake_veomni_engine = VeOmniEngineWithLMHead.__new__(VeOmniEngineWithLMHead)
    fake_veomni_engine.module = veomni_model
    fake_veomni_engine.model_config = SimpleNamespace(
        hf_config=veomni_model.config,
        tokenizer=_Tok(),
        processor=SimpleNamespace(image_token_id=248056, video_token_id=248057),
    )
    fake_veomni_engine.use_remove_padding = True
    fake_veomni_engine.use_ulysses_sp = False
    fake_veomni_engine.ulysses_sequence_parallel_size = 1
    fake_veomni_engine.pad_to_length = False
    fake_veomni_engine.pad_to_length_bucket = 1024
    fake_veomni_engine._router_replay = None

    from tensordict import TensorDict

    jagged_ids = torch.nested.nested_tensor(seq_ids, layout=torch.jagged, device=device)
    jagged_pos = torch.nested.nested_tensor(seq_pos, layout=torch.jagged, device=device)
    micro_batch = TensorDict(
        {
            "input_ids": jagged_ids,
            "position_ids": jagged_pos,
            "temperature": torch.tensor(seq_temps, device=device, dtype=torch.float32),
        },
        batch_size=[len(lengths)],
    )
    from verl.utils import tensordict_utils as tu

    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        use_fused_kernels=False,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
    )

    model_inputs, output_args = fake_veomni_engine.prepare_model_inputs(micro_batch)
    assert "cu_seq_lens_q" in model_inputs
    assert model_inputs["cu_seq_lens_q"].tolist() == [0, 37, 165, 1190]
    assert "_qwen35_scoring" in model_inputs

    with torch.inference_mode():
        veomni_packed_raw = veomni_model(**model_inputs)
        veomni_packed_out = fake_veomni_engine.prepare_model_outputs(
            veomni_packed_raw, output_args, micro_batch, None
        )
        veomni_packed_lp = veomni_packed_out["log_probs"].values()

        # Compare against HF packed (dropping VeOmni-only extra kwargs).
        hf_inputs = {
            k: v
            for k, v in model_inputs.items()
            if k not in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "image_mask", "video_mask")
        }
        hf_packed_lp = hf_model(**hf_inputs)["qwen35_scores"]["log_probs"]
        assert _diff_bits(veomni_packed_lp, hf_packed_lp) == 0

        # Compare each packed segment against independent B=1 unpacked VeOmni runs (zero bleed!).
        packed_labels = model_inputs["_qwen35_scoring"].labels
        for sl, s_ids, s_pos, s_temp in zip(seg_slices, seq_ids, seq_pos, seq_temps, strict=True):
            L = s_ids.numel()
            req_s = _scoring_req(
                torch.arange(L, device=device),
                packed_labels[sl],
                torch.full((L,), s_temp, device=device, dtype=torch.float32),
            )
            lp_s = veomni_model(
                input_ids=s_ids.unsqueeze(0),
                position_ids=s_pos.unsqueeze(0),
                _qwen35_scoring=req_s,
            )["qwen35_scores"]["log_probs"]
            assert _diff_bits(veomni_packed_lp[sl], lp_s) == 0

    # -----------------------------------------------------------------------
    # Check C: Full F+B backward (with gradient checkpointing) — Gate 2 parity vs HF!
    # -----------------------------------------------------------------------
    veomni_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    hf_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    veomni_model.train()
    hf_model.train()

    veomni_model.zero_grad(set_to_none=True)
    hf_model.zero_grad(set_to_none=True)

    loss_weights = torch.linspace(-0.5, 0.5, sum(lengths), device=device, dtype=torch.float32)

    veomni_fb_lp = veomni_model(**model_inputs)["qwen35_scores"]["log_probs"]
    hf_fb_lp = hf_model(**hf_inputs)["qwen35_scores"]["log_probs"]
    assert _diff_bits(veomni_fb_lp.detach(), hf_fb_lp.detach()) == 0

    (veomni_fb_lp * loss_weights).sum().backward()
    (hf_fb_lp * loss_weights).sum().backward()
    torch.cuda.synchronize()

    hf_params = dict(hf_model.named_parameters())
    checked_grads = 0
    for name, p_veomni in veomni_model.named_parameters():
        if not p_veomni.requires_grad:
            assert p_veomni.grad is None, f"frozen param got grad: {name}"
            continue
        p_hf = hf_params[name]
        assert p_veomni.grad is not None, f"missing VeOmni grad for {name}"
        assert p_hf.grad is not None, f"missing HF grad for {name}"
        assert torch.isfinite(p_veomni.grad).all(), f"non-finite VeOmni grad for {name}"
        cos = _cos_sim(p_veomni.grad, p_hf.grad)
        rel = _rel_l2(p_veomni.grad, p_hf.grad)
        assert cos > 0.9999, f"grad cos mismatch on {name}: cos={cos:.6f}, rel_l2={rel:.6f}"
        assert rel < 1e-2, f"grad rel_l2 mismatch on {name}: cos={cos:.6f}, rel_l2={rel:.6f}"
        checked_grads += 1

    assert checked_grads > 50

    del veomni_model, hf_model
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Check D: Untouched Default arm (native FA4 + FLA + Quack) on the same VeOmni stack
    # -----------------------------------------------------------------------
    from veomni.arguments import OpsImplementationConfig

    monkeypatch.syspath_prepend(str(Path("~/.cache/invariant_kernel/fla-source").expanduser()))
    default_ops = OpsImplementationConfig(
        attn_implementation="veomni_flash_attention_4",
        moe_implementation="fused_quack",
        rms_norm_gated_implementation="fla",
        causal_conv1d_implementation="fla",
        chunk_gated_delta_rule_implementation="fla",
    )
    default_model = build_foundation_model(
        config_path=_build_tiny_qwen35_config(),
        weights_path=None,
        torch_dtype="bfloat16",
        attn_implementation="veomni_flash_attention_4",
        ops_implementation=default_ops,
        init_device="cuda",
    )
    assert not getattr(default_model, "_qwen35_veomni_invariant_installed", False)
    _init_deterministic_qwen35_weights(default_model, seed=99)
    small_ids = torch.randint(10, 240000, (1, 64), device=device, dtype=torch.long)
    small_pos = torch.arange(64, device=device, dtype=torch.long).unsqueeze(0)
    small_cu = torch.tensor([0, 64], dtype=torch.int32, device=device)
    out_default = default_model(
        input_ids=small_ids,
        position_ids=small_pos,
        cu_seq_lens_q=small_cu,
        cu_seq_lens_k=small_cu,
        max_length_q=64,
        max_length_k=64,
    )
    assert torch.isfinite(out_default.logits).all()
    out_default.logits[:, :4, :16].float().sum().backward()
    assert default_model.lm_head.weight.grad is not None
    assert torch.isfinite(default_model.lm_head.weight.grad).all()
