# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fast CPU unit and CLI tests for the model-agnostic tiny checkpoint builder."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from _abi.tiny_models import (
    REGISTERED_SPECS,
    _build_clean_checkpoint_state_dict,
    _export_canonical_and_split_expert_weights,
    _qwen38_save_ckpt,
)
from entry.rl.validate import REPO_ROOT

_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from checkpoints.build_tiny_checkpoint import shrink_config_dict  # noqa: E402


def _run_builder(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "checkpoints" / "build_tiny_checkpoint.py"), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_shrink_config_dict_handles_flat_moe_dsa_full_width_and_tiny_experts() -> None:
    cfg = {
        "model_type": "synthetic_moe_dsa",
        "architectures": ["SyntheticMoEDsaForCausalLM"],
        "vocab_size": 154880,
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 78,
        "num_attention_heads": 64,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 3,
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
        "layer_types": ["indexed_attention"] * 78,
        "indexer_types": (["full", "full", "shared"] * 26),
        "index_topk_pattern": "FFS" * 26,
    }

    # Tier B: 8-GPU full-width-shallow (shrink depth to 4, keep width & 256 experts).
    shallow = shrink_config_dict(cfg, num_layers=4)
    assert shallow["num_hidden_layers"] == 4
    assert shallow["first_k_dense_replace"] == 3
    assert shallow["mlp_layer_types"] == ["dense", "dense", "dense", "sparse"]
    assert len(shallow["layer_types"]) == 4
    assert shallow["indexer_types"] == ["full", "full", "shared", "full"]
    assert shallow["index_topk_pattern"] == "FFSF"
    assert shallow["hidden_size"] == 6144
    assert shallow["n_routed_experts"] == 256

    # Edge: num_layers=3 must still preserve >=1 sparse layer when original had sparse layers.
    shallow3 = shrink_config_dict(cfg, num_layers=3)
    assert shallow3["first_k_dense_replace"] == 2
    assert shallow3["mlp_layer_types"] == ["dense", "dense", "sparse"]

    # Tier A: 1-GPU tiny (also shrink expert count).
    tiny_1gpu = shrink_config_dict(cfg, num_layers=3, num_experts=32)
    assert tiny_1gpu["n_routed_experts"] == 32
    assert tiny_1gpu["num_experts_per_tok"] == 8


def test_shrink_config_dict_handles_nested_multimodal_configs() -> None:
    mm_cfg = {
        "model_type": "synthetic_mm",
        "architectures": ["SyntheticMMForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 16,
            "layer_types": ["linear_attention"] * 12 + ["full_attention"] * 4,
            "ple_layer_ids": [2, 6, 12],
            "num_experts": 128,
            "num_experts_per_tok": 8,
        },
        "vision_config": {
            "depth": 27,
            "hidden_size": 1152,
        },
    }

    shrunk = shrink_config_dict(mm_cfg, num_layers=4, num_experts=16, vision_layers=1)
    tc = shrunk["text_config"]
    assert tc["num_hidden_layers"] == 4
    assert len(tc["layer_types"]) == 4
    assert tc["ple_layer_ids"] == [2]
    assert tc["num_experts"] == 16
    assert shrunk["vision_config"]["depth"] == 1


def test_cli_list_specs_matches_registered_specs_dynamically() -> None:
    proc = _run_builder("--list-specs")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["registered_tiny_specs"] == sorted(s.name for s in REGISTERED_SPECS)


def test_cli_dry_run_and_materialize_generic_llama_config(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "src_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": 256,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 8,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "PreTrainedTokenizerFast"}\n', encoding="utf-8")

    dry = _run_builder("--from-config", str(cfg_dir), "--num-layers", "2", "--dry-run")
    assert dry.returncode == 0, dry.stderr
    dry_payload = json.loads(dry.stdout)
    assert dry_payload["ok"] is True
    assert dry_payload["dry_run"] is True
    assert dry_payload["footprint"]["total_params"] > 0

    pytest.importorskip("transformers")
    out_dir = tmp_path / "out_tiny"
    mat = _run_builder("--from-config", str(cfg_dir), "--num-layers", "2", "--output-dir", str(out_dir))
    assert mat.returncode == 0, mat.stderr
    mat_payload = json.loads(mat.stdout)
    assert mat_payload["ok"] is True
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tiny_checkpoint_manifest.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["num_hidden_layers"] == 2
    assert any(p.suffix == ".safetensors" for p in out_dir.iterdir())


def test_shrink_and_slice_deepseek_v41_representative_6l(tmp_path: Path) -> None:
    import struct

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
        "text_config": {
            "model_type": "deepseek_v41_text",
            "num_hidden_layers": 40,
            "num_nextn_predict_layers": 3,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "dspark_target_layer_ids": [37, 38, 39],
        },
        "vision_config": {"num_hidden_layers": 32, "hidden_size": 1024},
    }

    shrunk = shrink_config_dict(cfg, layer_ids=[0, 1, 2, 3, 20, 24], strip_quantization=False)
    tc = shrunk["text_config"]
    assert tc["num_hidden_layers"] == 6
    assert tc["compress_ratios"] == [0, 0, 2, 2, 1, 1]
    assert tc["kv_source_layer_ids"] == [2, 4]
    assert tc["index_source_layer_ids"] == [2, 4, 5]
    assert tc["candidate_source_layer_id"] == 4
    assert tc["engram_layer_ids"] == [1]
    assert tc["engram_num_embeddings"] == [384006168]
    assert tc["num_nextn_predict_layers"] == 0
    assert tc["dspark_target_layer_ids"] == []
    assert shrunk["quantization_config"]["expert_dtype"] == "fp4"

    # Build a synthetic sharded safetensors checkpoint and slice [0, 1, 2, 3, 20, 24] -> [0..5].
    src_dir = tmp_path / "src_dsv41"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (src_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (src_dir / "encoding").mkdir()
    (src_dir / "encoding" / "encoding.py").write_text("# stub\n", encoding="utf-8")

    def _write_raw_shard(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
        hdr = {}
        off = 0
        payload = bytearray()
        for k, (dt, sh, raw) in tensors.items():
            hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
            off += len(raw)
            payload.extend(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))

    shard1_tensors = {
        "embed.weight": ("BF16", [2, 2], b"\x01\x02\x03\x04\x05\x06\x07\x08"),
        "layers.0.attn.w": ("F8_E4M3", [4], b"\x10\x11\x12\x13"),
        "layers.1.engram.embed.scale": ("F8_E8M0", [2], b"\x7f\x80"),
        "layers.20.attn.w": ("F8_E4M3", [4], b"\x20\x21\x22\x23"),
        "layers.24.attn.w": ("F8_E4M3", [4], b"\x30\x31\x32\x33"),
        "layers.5.attn.w": ("F8_E4M3", [4], b"\x99\x99\x99\x99"),
        "mtp.0.attn.w": ("F8_E4M3", [4], b"\xaa\xaa\xaa\xaa"),
    }
    _write_raw_shard(src_dir / "model-00001-of-00001.safetensors", shard1_tensors)
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(len(v[2]) for v in shard1_tensors.values())},
                "weight_map": {k: "model-00001-of-00001.safetensors" for k in shard1_tensors},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_tierb_6l"
    proc = _run_builder(
        "--from-config",
        str(src_dir),
        "--layer-ids",
        "0,1,2,3,20,24",
        "--slice-from-checkpoint",
        "--output-dir",
        str(out_dir),
    )
    assert proc.returncode == 0, proc.stderr
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    assert set(wm.keys()) == {
        "embed.weight",
        "layers.0.attn.w",
        "layers.1.engram.embed.scale",
        "layers.4.attn.w",
        "layers.5.attn.w",
    }
    assert idx["metadata"]["total_size"] == 8 + 4 + 2 + 4 + 4
    assert (out_dir / "encoding" / "encoding.py").is_file()
    assert (out_dir / "tokenizer.json").is_file()


def test_qwen38_save_ckpt_unpads_ple_ngram_shards_and_casts_bf16_except_a_log(
    tmp_path: Path,
) -> None:
    """`_qwen38_save_ckpt` and `_export_canonical_and_split_expert_weights` must slice VeOmni padded PLE shards (`512 -> 416`) to `rows_per_checkpoint_shard` in BF16 while keeping `.A_log` in FP32."""
    import torch

    class _FakePleModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rows_per_checkpoint_shard = 416
            self.ngram_embedding = torch.nn.ModuleDict(
                {
                    f"shard_{i}": torch.nn.Embedding(512, 160, dtype=torch.float32)
                    for i in range(4)
                }
            )
            self.kv_proj = torch.nn.Linear(64, 64, bias=False, dtype=torch.float32)

    class _FakeQwen38Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple = _FakePleModule()
            self.linear_attn = torch.nn.Module()
            self.linear_attn.A_log = torch.nn.Parameter(
                torch.linspace(-2.0, -0.5, 8, dtype=torch.float32)
            )
            self.saved_state_dict: dict[str, torch.Tensor] | None = None

        def save_pretrained(
            self,
            _ckpt_dir: Path,
            *,
            state_dict: dict[str, torch.Tensor] | None = None,
        ) -> None:
            self.saved_state_dict = state_dict

    class _FakeCfg:
        def save_pretrained(self, ckpt_dir: Path) -> None:
            (ckpt_dir / "config.json").write_text("{}\n", encoding="utf-8")

    model = _FakeQwen38Model()
    clean_sd = _build_clean_checkpoint_state_dict(model)
    for idx in range(4):
        key = f"ple.ngram_embedding.shard_{idx}.weight"
        assert clean_sd[key].shape == (416, 160)
        assert clean_sd[key].dtype is torch.bfloat16
    assert clean_sd["ple.kv_proj.weight"].dtype is torch.bfloat16
    assert clean_sd["linear_attn.A_log"].dtype is torch.float32

    canonical, split = _export_canonical_and_split_expert_weights(model)
    for exported in (dict(canonical), dict(split)):
        for idx in range(4):
            assert exported[f"ple.ngram_embedding.shard_{idx}.weight"].shape == (416, 160)
            assert exported[f"ple.ngram_embedding.shard_{idx}.weight"].dtype is torch.bfloat16
        assert exported["linear_attn.A_log"].dtype is torch.float32

    out_dir = tmp_path / "q38_tiny_ckpt"
    _qwen38_save_ckpt(model, _FakeCfg(), out_dir)
    assert model.saved_state_dict is not None
    for idx in range(4):
        shard_w = model.saved_state_dict[f"ple.ngram_embedding.shard_{idx}.weight"]
        assert shard_w.shape == (416, 160) and shard_w.dtype is torch.bfloat16
    assert model.saved_state_dict["linear_attn.A_log"].dtype is torch.float32
