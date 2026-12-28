# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for Qwen4-35B-A3B (`qwen4_moe`) four-upstream bridges, hooks, and RL recipes."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from invariant_kernel.kernels.qwen38.spec import (
    QWEN38_FLASH_NEXT_SPEC,
    QWEN4_35B_A3B_SPEC,
    is_qwen38_flash_next_config,
    is_qwen4_35b_config,
    is_qwen4_family_config,
    resolve_qwen4_spec,
)

def _qwen4_35b_config_dir(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "qwen4_35b_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    raw = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 248056,
        "video_token_id": 248057,
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "heads_per_ngram": 8,
            "ple_conv_kernel_size": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "eos_token_id": 248044,
            "vocab_size": 248320,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "indexed_attention",
            ]
            * 10,
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "deepstack_visual_indexes": [],
        },
    }
    (cfg_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return cfg_dir


@pytest.mark.vllm
def test_hf_qwen4_moe_bridge_loads_config_and_resolves_spec(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from transformers import AutoConfig

    from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
        install_hf_qwen4_moe_bridge,
    )

    assert install_hf_qwen4_moe_bridge() is True
    assert install_hf_qwen4_moe_bridge() is True

    cfg_dir = _qwen4_35b_config_dir(tmp_path)
    cfg = AutoConfig.from_pretrained(str(cfg_dir))

    assert cfg.model_type == "qwen4_exp"
    assert cfg.text_config.model_type == "qwen4_exp_text"
    assert cfg.text_config.hidden_size == 2048
    assert cfg.text_config.num_hidden_layers == 40
    assert list(cfg.text_config.ple_layer_ids) == [2]
    assert cfg.text_config.num_experts == 256
    assert cfg.text_config.num_experts_per_tok == 8
    assert cfg.text_config.num_attention_heads == 16
    assert cfg.text_config.num_key_value_heads == 2
    assert cfg.vision_config.out_hidden_size == 2048

    assert resolve_qwen4_spec(cfg) is QWEN4_35B_A3B_SPEC
    assert is_qwen4_35b_config(cfg) is True
    assert is_qwen4_family_config(cfg) is True
    assert is_qwen38_flash_next_config(cfg) is False


@pytest.mark.vllm
def test_vllm_qwen4_moe_bridge_compilation_sampler_gdn_and_fp8(tmp_path: Path) -> None:
    pytest.importorskip("vllm")
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from vllm.config import engram as vllm_engram
    from vllm.model_executor.models import config as vllm_models_config

    from invariant_kernel.integrations.vllm.compilation import (
        qwen4_35b_invariant_compilation_config,
    )
    from invariant_kernel.integrations.vllm.qwen3_8 import (
        fp8 as vllm_fp8,
        gdn as vllm_gdn,
        gr as vllm_gr,
        linear_configs as vllm_linear_configs,
        moe_complete as vllm_moe_complete,
    )
    from invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge import (
        install_vllm_qwen4_moe_bridge,
    )
    from invariant_kernel.integrations.vllm.sampling_v2 import (
        QWEN4_35B_V2_SAMPLER_CONFIG,
        get_v2_sampler_config,
    )
    from invariant_kernel.integrations.vllm.symm_p2p import _DEFAULT_ROW_PARALLEL_SHAPES

    assert install_vllm_qwen4_moe_bridge() is True
    assert install_vllm_qwen4_moe_bridge() is True

    supported_archs = ModelRegistry.get_supported_archs()
    assert "Qwen4MoeForConditionalGeneration" in supported_archs
    assert "Qwen4MoeForCausalLM" in supported_archs
    assert "Qwen4MoeForConditionalGeneration" in vllm_models_config.MODELS_CONFIG_MAP
    engram_fields = getattr(vllm_engram, "_ENGRAM_LAYER_ID_FIELDS", None)
    if isinstance(engram_fields, dict):
        assert engram_fields.get("Qwen4MoeForConditionalGeneration") == "ple_layer_ids"

    comp = qwen4_35b_invariant_compilation_config({})
    assert comp["mode"] == 3
    assert comp["backend"] == "inductor"
    assert comp["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert len(comp["splitting_ops"]) > 0

    assert get_v2_sampler_config("qwen4_35b") is QWEN4_35B_V2_SAMPLER_CONFIG
    assert (2048, 4096) in _DEFAULT_ROW_PARALLEL_SHAPES
    assert (2048, 4096) in vllm_linear_configs.QWEN4_35B_VLLM_SM100_SHAPES

    cfg = AutoConfig.from_pretrained(str(_qwen4_35b_config_dir(tmp_path)))
    gdn_info = vllm_gdn.validate_qwen38_gdn_config(cfg)
    assert gdn_info.num_layers == 40
    assert gdn_info.num_gdn_layers == 30
    assert gdn_info.hidden_size == 2048

    assert vllm_fp8.qwen38_fp8_policy(
        SimpleNamespace(additional_config={"qwen4_fp8_w8a8": True})
    ) == (
        True,
        True,
        False,
    )
    assert vllm_fp8.qwen38_fp8_policy(
        SimpleNamespace(
            additional_config={
                "qwen4_fp8_w8a8": True,
                "qwen4_fp8_use_ue8m0": False,
                "qwen4_fp8_include_gdn": True,
            }
        )
    ) == (True, False, True)

    # Dynamic E=256 MoE fake-op validation (no hardcoded 512).
    router_256 = torch.empty((256, 2048), dtype=torch.bfloat16)
    vllm_moe_complete._validate_rollout_fake_ep(
        router_256,
        torch.empty((256, 1024, 2048), dtype=torch.bfloat16),
        0,
        "Qwen4-35B rollout MoE",
    )
    vllm_moe_complete._validate_rollout_fake_ep(
        router_256,
        torch.empty((64, 1024, 2048), dtype=torch.bfloat16),
        3,
        "Qwen4-35B rollout MoE",
    )
    with pytest.raises(ValueError, match="local_experts"):
        vllm_moe_complete._validate_rollout_fake_ep(
            router_256,
            torch.empty((16, 1024, 2048), dtype=torch.bfloat16),
            0,
            "Qwen4-35B rollout MoE",
        )

    # Dynamic GR fake impl for H=2048 (hyper=8192 -> block width 2048).
    norm_gr = torch.empty((4, 8192), dtype=torch.bfloat16)
    gate_logits = torch.empty((4, 8192), dtype=torch.bfloat16)
    out_block = vllm_gr._qwen38_gr_gate_pdl_fake(norm_gr, gate_logits)
    assert tuple(out_block.shape) == (4, 2048)


@pytest.mark.vllm
def test_veomni_modeling_registry_and_qwen4_specs() -> None:
    pytest.importorskip("veomni")
    from veomni.models.registry import MODELING_REGISTRY
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
    )

    from invariant_kernel.integrations.veomni._common import (
        _COLOCATED_ROLLOUT_EP_MODEL_TYPES,
        install_qwen4_moe_veomni_verl_bridges,
    )
    from invariant_kernel.integrations.veomni import qwen3_8 as veomni_q38

    install_qwen4_moe_veomni_verl_bridges()
    install_qwen4_moe_veomni_verl_bridges()

    valid_keys = set(MODELING_REGISTRY.valid_keys())
    assert "qwen4_exp" in valid_keys
    assert "qwen4_moe" in valid_keys
    assert (
        MODELING_REGISTRY["qwen4_exp"]("Qwen4MoeForConditionalGeneration")
        is Qwen4ExpForConditionalGeneration
    )
    assert (
        MODELING_REGISTRY["qwen4_moe"]("Qwen4MoeForConditionalGeneration")
        is Qwen4ExpForConditionalGeneration
    )
    assert (
        MODELING_REGISTRY["qwen4_exp"]("Qwen4ExpForConditionalGeneration")
        is Qwen4ExpForConditionalGeneration
    )
    assert "qwen4_moe" in _COLOCATED_ROLLOUT_EP_MODEL_TYPES

    assert veomni_q38._QWEN4_35B_SPEC.num_experts == 256
    assert veomni_q38._QWEN4_35B_SPEC.expected_a_log_count == 30
    assert veomni_q38._QWEN4_35B_SPEC.expected_a_log_scalars == 960
    assert veomni_q38._spec_for_mode(spec=QWEN4_35B_A3B_SPEC) is veomni_q38._QWEN4_35B_SPEC
    assert (
        veomni_q38._spec_for_mode(spec=QWEN4_35B_A3B_SPEC, fp8_w8a8=True)
        is veomni_q38._QWEN4_35B_FP8_SPEC
    )
    assert veomni_q38._spec_for_mode(spec=QWEN38_FLASH_NEXT_SPEC) is veomni_q38._QWEN38_SPEC


@pytest.mark.vllm
def test_verl_multimodal_hooks_worker_ple_layer_ids_output_policy_and_gate1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("verl")
    pytest.importorskip("transformers")
    import transformers
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpModel

    from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import (
        install_qwen38_invariant_logprobs,
    )
    from invariant_kernel.integrations.veomni._common import (
        install_qwen4_moe_veomni_verl_bridges,
    )
    from invariant_kernel.integrations.verl.gate1 import GATE1_MODELS, resolve_model
    from invariant_kernel.integrations.verl.qwen3_8 import (
        output_policy as q38_output_policy,
        worker as q38_worker,
    )

    install_qwen4_moe_veomni_verl_bridges()

    # 1. VL_TYPE2INDEX entries for both qwen4_exp and qwen4_moe.
    from verl.workers.engine.veomni import utils as verl_veomni_utils

    expected_vl_ids = {"IMAGE_INPUT_INDEX": 248056, "VIDEO_INPUT_INDEX": 248057}
    assert verl_veomni_utils.VL_TYPE2INDEX["qwen4_exp"] == expected_vl_ids
    assert verl_veomni_utils.VL_TYPE2INDEX["qwen4_moe"] == expected_vl_ids

    # 2. hf_processor binds Qwen4ExpModel.get_rope_index on Qwen4VLProcessor (not None!).
    from verl.utils.tokenizer import tokenizer as verl_tok_mod

    class Qwen4VLProcessor:
        pass

    fake_cfg = SimpleNamespace(model_type="qwen4_exp", text_config=SimpleNamespace(hidden_size=2048))
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: Qwen4VLProcessor()),
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: fake_cfg),
    )
    proc = verl_tok_mod.hf_processor("/fake/qwen4_35b", trust_remote_code=True)
    assert isinstance(proc, Qwen4VLProcessor)
    assert proc.config is fake_cfg
    assert proc.get_rope_index.__func__ is Qwen4ExpModel.get_rope_index
    if hasattr(Qwen4ExpModel, "get_vision_position_ids"):
        assert proc.get_vision_position_ids.__func__ is Qwen4ExpModel.get_vision_position_ids

    # 3. worker.py derives _NGRAM_EMBEDDING_PARAM_PATH from 1-indexed ple_layer_ids=[2] -> layers.1.
    q4_hf_cfg = SimpleNamespace(
        model_type="qwen4_moe",
        language_model_only=False,
        text_config=SimpleNamespace(hidden_size=2048, ple_layer_ids=[2]),
    )
    assert q38_worker._ngram_embedding_param_paths(q4_hf_cfg) == (
        ".language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight.",
    )
    q4_ple3_cfg = SimpleNamespace(
        model_type="qwen4_moe",
        language_model_only=False,
        text_config=SimpleNamespace(hidden_size=2048, ple_layer_ids=[3]),
    )
    assert q38_worker._ngram_embedding_param_paths(q4_ple3_cfg) == (
        ".language_model.model.layers.2.ple.ple_embedding.ngram_embedding.weight.",
    )
    assert (
        q38_worker._is_ngram_embedding_cpu_offloaded(
            {"cpu_offload_gb": 48, "cpu_offload_params": ["layers.1"]},
            hf_config=q4_hf_cfg,
        )
        is True
    )
    assert (
        q38_worker._is_ngram_embedding_cpu_offloaded(
            {"cpu_offload_gb": 48, "cpu_offload_params": ["layers.2"]},
            hf_config=q4_hf_cfg,
        )
        is False
    )
    assert q38_worker._qwen38_sleep_preserve_parameter_names(
        q4_hf_cfg,
        {"cpu_offload_gb": 48, "cpu_offload_params": ["ngram_embedding"]},
    ) == ["visual.*", "*.ple.kv_proj.*", "*.ple.norm_*", "*.ple.conv1d.*"]

    # worker._preprocess_engine_kwargs dispatches qwen4_35b_invariant_compilation_config.
    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.build_cli_args_from_config = lambda cfg: []

    class _FakeHttpServer:
        def __init__(self, hf_config: Any) -> None:
            self.model_config = SimpleNamespace(hf_config=hf_config)

        def _preprocess_engine_kwargs(self, engine_kwargs: dict[str, Any]) -> None:
            engine_kwargs.setdefault("orig_called", True)

        async def _sleep_hybrid(self) -> None:
            return None

    fake_mod.vLLMHttpServer = _FakeHttpServer
    q38_worker._patch(fake_mod)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    srv = _FakeHttpServer(q4_hf_cfg)
    ek: dict[str, Any] = {"cpu_offload_gb": 48, "cpu_offload_params": ["ngram_embedding"]}
    srv._preprocess_engine_kwargs(ek)
    assert ek["compilation_config"]["mode"] == 3
    assert ek["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert len(ek["compilation_config"]["splitting_ops"]) > 0

    # 4. output_policy.py enforces vocab_size=248320 for Qwen4-35B and 248077 for Qwen3.8.
    from verl.utils import torch_functional as verl_functional
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    monkeypatch.setattr(
        FSDPEngineWithLMHead,
        "prepare_model_inputs",
        FSDPEngineWithLMHead.prepare_model_inputs,
    )
    monkeypatch.setattr(
        FSDPEngineWithLMHead,
        "prepare_model_outputs",
        FSDPEngineWithLMHead.prepare_model_outputs,
    )
    monkeypatch.setattr(
        verl_functional,
        "entropy_from_logits",
        verl_functional.entropy_from_logits,
    )
    install_qwen38_invariant_logprobs(strict=True)
    q38_output_policy.install_qwen38_output_policy()
    q38_output_policy.install_qwen38_output_policy()

    labels = torch.tensor([10, 11, 12])
    micro = {
        "input_ids": torch.nested.nested_tensor([labels], layout=torch.jagged),
        "use_remove_padding": False,
        "calculate_entropy": True,
    }
    args = {"input_ids_rmpad_rolled": labels, "temperature": torch.ones(1)}

    q4_engine = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen4_exp",
                text_config=SimpleNamespace(hidden_size=2048),
            ),
            tokenizer=range(248320),
            processor=SimpleNamespace(image_token_id=248056, video_token_id=248057),
        ),
        engine_config=SimpleNamespace(entropy_checkpointing=False, batch_invariant=False),
    )
    logits = torch.randn(1, 3, 248320, dtype=torch.bfloat16, requires_grad=True)
    out = FSDPEngineWithLMHead.prepare_model_outputs(
        q4_engine, SimpleNamespace(logits=logits), args, micro, None
    )
    (-out["log_probs"].values().mean()).backward()
    assert torch.count_nonzero(logits.grad[..., [248056, 248057]]) == 0

    bad_q4_engine = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen4_exp",
                text_config=SimpleNamespace(hidden_size=2048),
            ),
            tokenizer=range(248077),
            processor=SimpleNamespace(image_token_id=248056, video_token_id=248057),
        ),
        engine_config=SimpleNamespace(entropy_checkpointing=False, batch_invariant=False),
    )
    with pytest.raises(RuntimeError, match="Qwen4-35B RL tokenizer output policy changed"):
        FSDPEngineWithLMHead.prepare_model_outputs(
            bad_q4_engine,
            SimpleNamespace(logits=torch.randn(1, 3, 248320, dtype=torch.bfloat16)),
            args,
            micro,
            None,
        )

    # 5. Gate 1 model registry includes qwen4_35b.
    assert resolve_model("qwen4_35b") is GATE1_MODELS["qwen4_35b"]
    assert GATE1_MODELS["qwen4_35b"].name == "Qwen4-35B-A3B"


@pytest.mark.vllm
def test_qwen4_vision_install_tp1_vs_tp4(monkeypatch: pytest.MonkeyPatch) -> None:
    from invariant_kernel.integrations.transformers.qwen3_8 import vision as q4_vision

    class _FakeVllmLinear(torch.nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty((out_f, in_f), dtype=torch.bfloat16))
            self.bias = torch.nn.Parameter(torch.empty((out_f,), dtype=torch.bfloat16))

    class _FakeBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.proj = _FakeVllmLinear(1152, 1152)
            self.mlp = torch.nn.Module()
            self.mlp.linear_fc2 = _FakeVllmLinear(4304, 1152)

    class _FakeVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="qwen4_moe_vision",
                out_hidden_size=2048,
                hidden_size=1152,
                intermediate_size=4304,
                patch_size=16,
                temporal_patch_size=2,
            )
            self.patch_embed = torch.nn.Module()
            self.patch_embed.proj = torch.nn.Conv3d(3, 1152, kernel_size=(2, 16, 16))
            self.pos_embed = torch.nn.Embedding(2304, 1152)
            self.blocks = torch.nn.ModuleList([_FakeBlock() for _ in range(27)])
            self.merger = torch.nn.Module()
            self.merger.linear_fc2 = _FakeVllmLinear(4608, 2048)

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="qwen4_moe",
                text_config=SimpleNamespace(hidden_size=2048),
            )
            self.model = torch.nn.Module()
            self.model.visual = _FakeVisual()

    monkeypatch.setattr(
        q4_vision,
        "install_qwen35_vllm_vision_frontend",
        lambda model, strict=True: {"blocks": 27},
    )

    m_tp1 = _FakeModel()
    orig_proj_fwd = m_tp1.model.visual.blocks[0].attn.proj.forward
    c_tp1 = q4_vision.install_qwen4_vision_hf_forward(
        m_tp1,
        spec=QWEN4_35B_A3B_SPEC,
        tp_size=1,
    )
    assert c_tp1["vision_tp_size"] == 1
    assert c_tp1["row_parallel_projections"] == 0
    assert m_tp1.model.visual.blocks[0].attn.proj.forward == orig_proj_fwd

    m_tp4 = _FakeModel()
    orig_proj_fwd_4 = m_tp4.model.visual.blocks[0].attn.proj.forward
    c_tp4 = q4_vision.install_qwen4_vision_hf_forward(
        m_tp4,
        spec=QWEN4_35B_A3B_SPEC,
        tp_size=4,
    )
    assert c_tp4["vision_tp_size"] == 4
    assert c_tp4["row_parallel_projections"] == 27 * 2 + 1
    assert m_tp4.model.visual.blocks[0].attn.proj.forward != orig_proj_fwd_4
    assert m_tp4.model.visual._qwen4_vision_tp_size == 4


@pytest.mark.vllm
@pytest.mark.parametrize(
    "recipe",
    [
        "configs/rl/recipes/qwen4_35b_dapo.yaml",
        "configs/rl/recipes/qwen4_35b_dapo_fp8.yaml",
        "configs/rl/recipes/qwen4_35b_geo3k.yaml",
        "configs/rl/recipes/qwen4_35b_geo3k_fp8.yaml",
    ],
)
def test_qwen4_35b_rl_recipes_validate_and_isolate_across_arms(recipe: str) -> None:
    import importlib.util

    from entry.rl.main import compose_recipe
    from entry.rl.validate import validate_arm_isolation, validate_rl_config

    has_verl_schema = all(
        importlib.util.find_spec(m) is not None for m in ("verl", "omegaconf", "hydra")
    )

    composed_by_arm = {}
    for arm in (
        "native_veomni",
        "native_veomni_tis",
        "native_veomni_sc",
        "invariant_veomni",
        "invariant_veomni_fp8",
    ):
        composed = compose_recipe(recipe, arm=arm)
        report = validate_rl_config(
            composed.config,
            arm=arm,
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=has_verl_schema,
        )
        assert report["ok"], f"{recipe} x {arm} failed validation: {report['errors']}"
        cfg = composed.config
        assert cfg["trainer"]["nnodes"] == 1
        assert cfg["trainer"]["n_gpus_per_node"] == 8
        assert cfg["trainer"]["save_freq"] == -1
        ar = cfg["actor_rollout_ref"]
        assert ar["model"]["trust_remote_code"] is True
        assert ar["model"]["use_remove_padding"] is True
        actor = ar["actor"]
        assert actor["use_remove_padding"] is True
        assert actor["use_dynamic_bsz"] is True
        assert actor["ppo_max_token_len_per_gpu"] == 65536
        assert actor["veomni"]["fsdp_size"] == 8
        assert actor["veomni"]["expert_parallel_size"] == 1
        assert actor["veomni"]["enable_fsdp_offload"] is False
        assert actor["veomni"]["param_offload"] is True
        assert actor["veomni"]["optimizer_offload"] is True
        rollout = ar["rollout"]
        assert rollout["tensor_model_parallel_size"] == 1
        assert rollout["gpu_memory_utilization"] == pytest.approx(0.75)
        vllm_ek = rollout["engine_kwargs"]["vllm"]
        assert vllm_ek["cpu_offload_gb"] == 48
        assert vllm_ek["cpu_offload_params"] == ["ngram_embedding"]
        assert vllm_ek["trust_remote_code"] is True
        assert vllm_ek["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        composed_by_arm[arm] = composed

    for other_arm in (
        "invariant_veomni",
        "native_veomni_tis",
        "native_veomni_sc",
        "invariant_veomni_fp8",
    ):
        iso = validate_arm_isolation(
            composed_by_arm[other_arm].config,
            composed_by_arm["native_veomni"].config,
            arm_a=other_arm,
            arm_b="native_veomni",
        )
        assert iso["ok"], f"{recipe}: {other_arm} vs native_veomni -> {iso['violations']}"

    iso_fp8_bf16 = validate_arm_isolation(
        composed_by_arm["invariant_veomni_fp8"].config,
        composed_by_arm["invariant_veomni"].config,
        arm_a="invariant_veomni_fp8",
        arm_b="invariant_veomni",
    )
    assert iso_fp8_bf16["ok"], iso_fp8_bf16["violations"]
    assert iso_fp8_bf16["diff_count"] == 3


@pytest.mark.vllm
def test_dispatch_to_verl_routes_qwen4_35b_and_fp8(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    import verl.trainer.main_ppo as upstream_main_ppo

    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo
    from invariant_kernel.integrations.veomni import qwen3_8 as veomni_q38
    from invariant_kernel.integrations.verl import gate1 as verl_gate1
    from entry.rl import main as rl_main

    patch_calls: list[tuple[str, bool]] = []
    gate_calls: list[str] = []
    runner_calls: list[Any] = []
    fake_runner_cls = object()

    monkeypatch.setattr(
        veomni_q38,
        "apply_qwen4_veomni_verl_patches",
        lambda *, spec=QWEN38_FLASH_NEXT_SPEC, fp8_w8a8=False, **kw: patch_calls.append(
            (spec.slug, bool(fp8_w8a8))
        ),
    )
    monkeypatch.setattr(veomni_q38, "get_qwen4_35b_veomni_task_runner", lambda: fake_runner_cls)
    monkeypatch.setattr(
        verl_gate1, "install_rl_gate1_capture", lambda model: gate_calls.append(model)
    )
    monkeypatch.setattr(
        upstream_main_ppo,
        "run_ppo",
        lambda cfg, task_runner_class=None: runner_calls.append((cfg, task_runner_class)),
    )
    monkeypatch.setattr(rl_main, "_coerce_ray_env_vars", lambda cfg: {})
    monkeypatch.setattr(
        "hydra.compose", lambda **kw: OmegaConf.create({"trainer": {"use_v1": True}})
    )
    monkeypatch.setattr(
        "verl.trainer.main_ppo.run_ppo",
        lambda cfg, task_runner_class=None: runner_calls.append((cfg, task_runner_class)),
    )
    monkeypatch.setattr("verl.utils.config.validate_config", lambda *a, **k: None, raising=False)
    monkeypatch.setattr("verl.trainer.ppo.utils.need_critic", lambda *a, **k: False, raising=False)
    monkeypatch.setattr(
        "verl.trainer.ppo.utils.need_reference_policy", lambda *a, **k: False, raising=False
    )

    for recipe_path, expected_fp8 in (
        ("configs/rl/recipes/qwen4_35b_dapo.yaml", False),
        ("configs/rl/recipes/qwen4_35b_dapo_fp8.yaml", True),
    ):
        composed = rl_main.compose_recipe(recipe_path)
        rl_main._dispatch_to_verl(composed)
        assert patch_calls[-1] == ("qwen4_35b", expected_fp8)
        assert gate_calls[-1] == "qwen4_35b"
        assert runner_calls[-1][1] is fake_runner_cls

    # Verify Qwen4_35BVeOmniInvariantTaskRunner.run also forwards spec & fp8_w8a8.
    runner_cls = veomni_main_ppo.Qwen4_35BVeOmniInvariantTaskRunner.__ray_metadata__.modified_class
    monkeypatch.setattr(veomni_main_ppo, "check_rollout_sampling", lambda *a, **k: None)
    monkeypatch.setattr(
        veomni_main_ppo, "install_rl_gate1_capture", lambda model: gate_calls.append(model)
    )
    monkeypatch.setattr(
        veomni_main_ppo._UPSTREAM_TASK_RUNNER_CLASS,
        "run",
        lambda self, cfg: "ran",
    )
    dummy_self = runner_cls.__new__(runner_cls)
    for ext_lib, expected_fp8 in (
        ("invariant_kernel.integrations.veomni.verl_qwen4_35b_fp8", True),
        ("invariant_kernel.integrations.veomni.verl_qwen4_35b", False),
    ):
        fake_cfg = SimpleNamespace(
            trainer=SimpleNamespace(use_v1=True),
            actor_rollout_ref=SimpleNamespace(
                model=SimpleNamespace(external_lib=ext_lib),
                rollout=SimpleNamespace(),
            ),
        )
        assert runner_cls.run(dummy_self, fake_cfg) == "ran"
        assert patch_calls[-1] == ("qwen4_35b", expected_fp8)
        assert gate_calls[-1] == "qwen4_35b"


@pytest.mark.vllm
def test_vllm_035_qwen38_plugin_guards_and_flashinfer_qsa_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify vLLM 0.35.0 SHA/version guards, hc_lowrank support, and FlashInfer QSA prefill disable."""
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.rope_alignment import (
        register_training_aligned_rope,
    )
    from invariant_kernel.integrations.vllm.qwen3_8 import (
        gr as vllm_gr,
        linear_configs as vllm_linear_configs,
        moe_complete as vllm_moe_complete,
        ple as vllm_ple,
        qsa as vllm_qsa,
        qsa_output_gate as vllm_qsa_output_gate,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)

    rope_status = register_training_aligned_rope()
    assert all(rope_status.values()), rope_status

    lin_info = vllm_linear_configs.install_qwen38_linear_configs_vllm()
    assert lin_info["shape_count"] > 0

    assert vllm_gr.install_qwen38_gr_vllm() is True
    # Verify hc_lowrank (vLLM 0.35.0) and legacy lora_rank (vLLM <=0.32) both resolve.
    assert vllm_gr._module_lowrank(SimpleNamespace(hc_lowrank=320)) == 320
    assert vllm_gr._module_lowrank(SimpleNamespace(lora_rank=256)) == 256

    assert vllm_ple.install_qwen38_ple_norm_vllm() is True
    assert vllm_moe_complete.install_qwen38_complete_moe() is True

    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia import qsa as native_qsa_owner
    from vllm.models.qwen4_exp.nvidia.ops import qsa_flashinfer as native_qsa_fi

    assert vllm_qsa.install_qwen38_qsa_candidate() is True
    vllm_qsa_output_gate.install_qwen38_qsa_output_gate()

    # vLLM 0.35.0 FlashInfer QSA prefill bypass must be disabled under invariant candidate.
    assert (
        native_qsa_owner.is_flashinfer_qsa_supported(
            torch.bfloat16, 4, 512, 256, 24, 2
        )
        is False
    )
    assert (
        native_qsa_fi.is_flashinfer_qsa_supported(
            torch.bfloat16, 4, 512, 256, 24, 2
        )
        is False
    )

    # _v32_fixed_sparse_paged_attention must accept valid_counts=None and fail closed on HiSparse.
    with pytest.raises(RuntimeError, match="HiSparse"):
        vllm_qsa._v32_fixed_sparse_paged_attention(
            torch.empty((1, 24, 256), dtype=torch.bfloat16),
            torch.empty((1, 16, 2, 256), dtype=torch.bfloat16),
            torch.empty((1, 16, 2, 256), dtype=torch.bfloat16),
            torch.zeros((1, 2052), dtype=torch.int32),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            output_gate=torch.empty((1, 24, 256), dtype=torch.bfloat16),
            valid_counts=torch.ones((1,), dtype=torch.int32),
        )


@pytest.mark.vllm
def test_transformers_527_compression_mask_and_topk_indexer_abi() -> None:
    """Verify [B, S+1] compression mask validation and PR #51202 topk_indices backward ABI."""
    pytest.importorskip("transformers")
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextAttention

    from invariant_kernel.integrations.transformers._packed_row_metadata import (
        validate_right_padded_lengths,
    )
    from invariant_kernel.integrations.transformers.qwen3_8 import attention as q38_attn

    # Valid stateless compression mask: row0 has 3 valid tokens of 5, row1 has 5 of 5.
    comp_mask = torch.tensor(
        [[0, 1, 2, 3, 3, 3], [0, 1, 2, 3, 4, 5]], dtype=torch.long
    )
    assert validate_right_padded_lengths(comp_mask, 2, 5) == [3, 5]
    lengths, qpos, token_to_req, starts = q38_attn._qsa_dense_metadata_uncached(
        comp_mask, 2, 5, comp_mask.device
    )
    assert lengths.tolist() == [3, 5]
    assert qpos.tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    assert token_to_req.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert starts.tolist() == [0, 5]

    # Reject non-zero prefix, left padding, and packed jumps > 1.
    with pytest.raises(RuntimeError, match="cache prefix"):
        validate_right_padded_lengths(
            torch.tensor([[-1, 0, 1, 2, 3, 4]], dtype=torch.long), 1, 5
        )
    with pytest.raises(RuntimeError, match="left padding"):
        validate_right_padded_lengths(
            torch.tensor([[0, 0, 1, 2, 3, 4]], dtype=torch.long), 1, 5
        )
    with pytest.raises(RuntimeError, match="packed"):
        validate_right_padded_lengths(
            torch.tensor([[0, 1, 2, 4, 5, 6]], dtype=torch.long), 1, 5
        )

    # Verify _qsa_saved_route_indexer yields 3D int32 topk_indices on transformers >= 5.26.
    dummy_mod = Qwen4ExpTextAttention.__new__(Qwen4ExpTextAttention)
    torch.nn.Module.__init__(dummy_mod)
    dummy_mod.indexer = torch.nn.Module()
    selected = torch.tensor([[0, -1], [0, 1], [0, -1], [0, 1]], dtype=torch.int32)
    with q38_attn._qsa_saved_route_indexer(
        dummy_mod, selected, comp_mask, batch=2, sequence=2
    ):
        out_topk = dummy_mod.indexer.forward(None)
        assert out_topk.shape == (2, 2, 2)
        assert out_topk.dtype == torch.int32
        assert torch.equal(out_topk, selected.view(2, 2, 2))
    assert "forward" not in dummy_mod.indexer.__dict__
