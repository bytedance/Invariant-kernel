# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU anti-regression tests for VeOmni-aware FSDP2 checkpoint merging in eval_checkpoint."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tools.release import eval_checkpoint as ec


class _FakeDTensor:
    """Minimal stand-in matching ``FSDPModelMerger._extract_device_mesh_info`` DTensor ABI."""

    def __init__(self, mesh: np.ndarray, mesh_dim_names: tuple[str, ...]) -> None:
        self.device_mesh = SimpleNamespace(mesh=mesh, mesh_dim_names=mesh_dim_names)


def _instantiate_veomni_aware_merger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    use_cpu_initialization: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Run ``merge_verl_fsdp_to_hf`` with stubbed I/O to capture the real merger instance."""
    from verl.model_merger import fsdp_model_merger

    captured: dict[str, Any] = {"events": []}

    def _fake_init(self, config) -> None:
        self.config = config
        captured["config"] = config
        captured["merger"] = self

    def _fake_merge_and_save(self) -> None:
        captured["events"].append("merge_and_save")

    def _fake_cleanup(self) -> None:
        captured["events"].append("cleanup")

    monkeypatch.setattr(fsdp_model_merger.FSDPModelMerger, "__init__", _fake_init)
    monkeypatch.setattr(
        fsdp_model_merger.FSDPModelMerger, "merge_and_save", _fake_merge_and_save
    )
    monkeypatch.setattr(fsdp_model_merger.FSDPModelMerger, "cleanup", _fake_cleanup)

    actor_dir = tmp_path / "global_step_10" / "actor"
    target_dir = actor_dir / "merged_hf"
    ec.merge_verl_fsdp_to_hf(
        actor_dir,
        target_dir,
        use_cpu_initialization=use_cpu_initialization,
    )
    return captured["merger"], captured


@pytest.mark.parametrize(
    ("raw_dim_names", "mesh_shape", "expected_dim_names", "expect_log"),
    [
        (("dp_shard",), (8,), ("fsdp",), True),
        (("dp_replicate", "dp_shard"), (2, 4), ("ddp", "fsdp"), True),
        (("dp", "fsdp"), (2, 4), ("ddp", "fsdp"), True),
        (("fsdp",), (8,), ("fsdp",), False),
        (("ddp", "fsdp"), (2, 4), ("ddp", "fsdp"), False),
    ],
)
def test_veomni_aware_fsdp_model_merger_normalizes_device_mesh_dim_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    raw_dim_names: tuple[str, ...],
    mesh_shape: tuple[int, ...],
    expected_dim_names: tuple[str, ...],
    expect_log: bool,
) -> None:
    from verl.model_merger import fsdp_model_merger

    merger, captured = _instantiate_veomni_aware_merger(
        monkeypatch, tmp_path, use_cpu_initialization=True
    )
    assert type(merger).__name__ == "_VeOmniAwareFSDPModelMerger"
    assert isinstance(merger, fsdp_model_merger.FSDPModelMerger)
    assert captured["events"] == ["merge_and_save", "cleanup"]
    cfg = captured["config"]
    assert cfg.operation == "merge"
    assert cfg.backend == "fsdp"
    assert cfg.trust_remote_code is True
    assert cfg.use_cpu_initialization is True
    assert Path(cfg.hf_model_config_path) == (tmp_path / "global_step_10" / "actor" / "huggingface").resolve()

    mesh_arr = np.arange(int(np.prod(mesh_shape)), dtype=np.int64).reshape(mesh_shape)
    fake_param = _FakeDTensor(mesh=mesh_arr, mesh_dim_names=raw_dim_names)
    monkeypatch.setattr(fsdp_model_merger, "DTensor", _FakeDTensor)

    capsys.readouterr()
    out_mesh, out_dim_names = merger._extract_device_mesh_info(
        {"model.embed_tokens.weight": fake_param},
        world_size=int(np.prod(mesh_shape)),
    )
    stdout = capsys.readouterr().out

    assert np.array_equal(out_mesh, mesh_arr)
    assert out_dim_names == expected_dim_names
    if expect_log:
        assert "Normalized VeOmni FSDP2 mesh_dim_names" in stdout
        assert str(raw_dim_names) in stdout
        assert str(expected_dim_names) in stdout
    else:
        assert "Normalized VeOmni FSDP2 mesh_dim_names" not in stdout


def test_veomni_aware_fsdp_model_merger_handles_non_dtensor_state_dict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    merger, _ = _instantiate_veomni_aware_merger(monkeypatch, tmp_path)
    out_mesh, out_dim_names = merger._extract_device_mesh_info(
        {"model.embed_tokens.weight": torch.zeros((4, 4))},
        world_size=8,
    )
    assert np.array_equal(out_mesh, np.array([8], dtype=np.int64))
    assert out_dim_names == ("fsdp",)
