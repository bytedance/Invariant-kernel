# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
import importlib
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROVIDER = ROOT / "src/invariant_kernel/kernels/common/training_vision.py"
ADAPTER = (
    ROOT
    / "src/invariant_kernel/integrations/transformers/gemma4/invariant_vision.py"
)
PROVENANCE = ROOT / "provenance/training_vision_provider.toml"

EXPECTED_PROVIDERS = (
    "linear_batch_invariant",
    "bmm_batch_invariant",
    "softmax_batch_invariant",
    "_log_softmax_batch_invariant",
    "mean_batch_invariant",
    "mean_dim",
    "rms_norm_batch_invariant",
)


def test_training_vision_provider_import_and_inventory() -> None:
    module = importlib.import_module("invariant_kernel.kernels.common.training_vision")
    assert module.VISION_PROVIDER_SYMBOLS == EXPECTED_PROVIDERS
    assert tuple(module.__all__) == EXPECTED_PROVIDERS
    for symbol in EXPECTED_PROVIDERS:
        assert callable(getattr(module, symbol))


def test_training_vision_provider_is_scoped_source_extraction() -> None:
    source = PROVIDER.read_text()
    tree = ast.parse(source)
    functions = {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert set(EXPECTED_PROVIDERS) <= functions
    assert {
        "matmul_kernel_persistent",
        "bmm_kernel",
        "mean_kernel",
        "_rms_norm_kernel",
    } <= functions
    for excluded in (
        "import vllm",
        "os.environ",
        "torch.library.Library",
        "cu_seqlens",
        "sequence_packing",
        "vision_timing",
    ):
        assert excluded not in source


def test_training_vision_adapter_uses_only_public_provider() -> None:
    source = ADAPTER.read_text()
    assert "from invariant_kernel.kernels.common import training_vision as batch_invariant" in source
    assert "from vllm.model_executor.layers import batch_invariant" not in source
    assert "batch_invariant.gemma4_vision_rotary_forward(" not in source
    assert "module.forward = MethodType(_vision_rotary_forward" not in source
    assert "batch_invariant._log_softmax_batch_invariant" in source
    assert "original_cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()" in source
    assert "torch.backends.cuda.enable_cudnn_sdp(False)" in source
    assert "torch.backends.cuda.enable_cudnn_sdp(original_cudnn_sdp)" in source


def test_training_vision_provider_provenance_is_complete() -> None:
    record = tomllib.loads(PROVENANCE.read_text())
    assert record["destination"] == "src/invariant_kernel/kernels/common/training_vision.py"
    assert [source["blob"] for source in record["source"]] == [
        "28a83bf718bdc661daa45eba85c31072f930a87f",
    ]
    assert all(record["exclusions"].values())
