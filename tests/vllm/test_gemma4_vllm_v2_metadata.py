# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for Gemma 4 vLLM 0.32 V2 CommonAttentionMetadata & spawn defaults."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _forbid_compute_token_to_req_indices(*_args, **_kwargs) -> torch.Tensor:
    raise AssertionError("FA4 full-attention builder must not launch compute_token_to_req_indices")


def _make_vllm_config(
    *,
    num_heads_q: int = 16,
    num_heads_kv: int = 2,
    head_size: int = 512,
    max_model_len: int = 512,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 256,
    speculative_config=None,
):
    from vllm.config import CUDAGraphMode

    model_config = SimpleNamespace(
        max_model_len=max_model_len,
        rswa_window=None,
        get_num_attention_heads=lambda _pc: num_heads_q,
        get_num_kv_heads=lambda _pc: num_heads_kv,
        get_head_size=lambda: head_size,
    )
    compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        cudagraph_capture_sizes=[1, 2, 4],
        static_forward_context={},
    )
    scheduler_config = SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    parallel_config = SimpleNamespace(tensor_parallel_size=1)
    return SimpleNamespace(
        model_config=model_config,
        compilation_config=compilation_config,
        scheduler_config=scheduler_config,
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )


def _make_real_common_attn_metadata(
    *,
    query_starts: list[int],
    seq_lens: list[int],
    num_blocks_per_req: int,
    extra_block_table_rows: int = 0,
    seq_lens_cpu_upper_bound: list[int] | None = None,
    mm_req_doc_ranges: dict[int, list[tuple[int, int]]] | None = None,
    max_seq_len: int | None = None,
):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    num_reqs = len(seq_lens)
    assert len(query_starts) == num_reqs + 1
    qlens = [b - a for a, b in zip(query_starts, query_starts[1:])]
    num_actual_tokens = query_starts[-1]
    max_query_len = max(qlens) if qlens else 0
    resolved_max_seq_len = max_seq_len if max_seq_len is not None else max(seq_lens, default=0)

    qsl = torch.tensor(query_starts, dtype=torch.int32)
    sl = torch.tensor(seq_lens, dtype=torch.int32)
    sl_ub = (
        torch.tensor(seq_lens_cpu_upper_bound, dtype=torch.int32)
        if seq_lens_cpu_upper_bound is not None
        else None
    )
    bt = torch.arange(
        (num_reqs + extra_block_table_rows) * num_blocks_per_req,
        dtype=torch.int32,
    ).view(num_reqs + extra_block_table_rows, num_blocks_per_req)
    slot_mapping = torch.arange(num_actual_tokens, dtype=torch.int64)

    return CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=sl,
        num_reqs=num_reqs,
        num_actual_tokens=num_actual_tokens,
        max_query_len=max_query_len,
        max_seq_len=resolved_max_seq_len,
        block_table_tensor=bt,
        slot_mapping=slot_mapping,
        seq_lens_cpu_upper_bound=sl_ub,
        mm_req_doc_ranges=mm_req_doc_ranges,
    )


def test_gemma4_full_builder_real_vllm032_common_attention_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    import vllm.v1.attention.ops.metadata as vllm_meta_ops
    from vllm.platforms import current_platform

    from invariant_kernel.integrations.vllm.backends.full import (
        BatchInvariantAttentionMetadata,
        BatchInvariantAttentionMetadataBuilder,
    )

    monkeypatch.setattr(
        vllm_meta_ops, "compute_token_to_req_indices", _forbid_compute_token_to_req_indices
    )
    monkeypatch.setattr(current_platform, "is_device_capability", lambda _cap: False)

    vllm_config = _make_vllm_config(num_heads_q=16, num_heads_kv=2, head_size=512, max_model_len=512)
    kv_spec = SimpleNamespace(block_size=32, num_kv_heads=2, head_size=512)
    builder = BatchInvariantAttentionMetadataBuilder(
        kv_spec, ["model.layers.5.self_attn.attn"], vllm_config, torch.device("cpu")
    )

    # 1. Prefill / ragged batch with real CommonAttentionMetadata (no seq_lens_cpu attr!),
    #    trailing padded block_table rows, and mm_req_doc_ranges stripped safely.
    mm_ranges = {0: [(2, 10)]}
    cam_prefill = _make_real_common_attn_metadata(
        query_starts=[0, 17, 49],
        seq_lens=[65, 32],
        num_blocks_per_req=16,
        extra_block_table_rows=2,
        seq_lens_cpu_upper_bound=[65, 32],
        mm_req_doc_ranges=mm_ranges,
    )
    assert not hasattr(cam_prefill, "seq_lens_cpu")

    cpu_syncs = 0
    orig_tensor_cpu = torch.Tensor.cpu

    def _counting_cpu(self, *args, **kwargs):
        nonlocal cpu_syncs
        if self.data_ptr() == cam_prefill.seq_lens.data_ptr():
            cpu_syncs += 1
        return orig_tensor_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", _counting_cpu)
    md_prefill = builder.build(0, cam_prefill)
    assert cpu_syncs == 0, "build() must use seq_lens_cpu_upper_bound without seq_lens.cpu() sync"
    assert isinstance(md_prefill, BatchInvariantAttentionMetadata)
    assert md_prefill.mm_prefix_range_tensor is None
    assert cam_prefill.mm_req_doc_ranges == mm_ranges
    assert md_prefill.fa4_frontend is builder.fa4_dynamic
    assert md_prefill.fa4_frontend.starts == (0, 17, 49)
    assert md_prefill.fa4_frontend.lengths == (65, 32)
    assert md_prefill.fa4_frontend.table.shape == (2, 3)
    assert torch.equal(md_prefill.fa4_frontend.usedk, torch.tensor([65, 32], dtype=torch.int32))
    assert torch.equal(md_prefill.fa4_frontend.usedq, torch.tensor([17, 32], dtype=torch.int32))
    assert not hasattr(md_prefill, "token_to_request")

    # 2. Padded FULL CUDA Graph single-token decode (3 live reqs + 1 trailing padded req).
    cam_decode = _make_real_common_attn_metadata(
        query_starts=[0, 1, 2, 3, 3],
        seq_lens=[40, 80, 120, 0],
        num_blocks_per_req=16,
        seq_lens_cpu_upper_bound=[40, 80, 120, 0],
    )
    md_decode = builder.build(0, cam_decode)
    assert md_decode.fa4_frontend is builder.fa4_graph[4]
    assert md_decode.fa4_frontend.graph_capacity == 512
    assert md_decode.fa4_frontend.lengths == (40, 80, 120, 0)
    assert torch.equal(
        md_decode.fa4_frontend.usedk, torch.tensor([40, 80, 120, 0], dtype=torch.int32)
    )
    assert torch.equal(
        md_decode.fa4_frontend.usedq, torch.tensor([1, 1, 1, 0], dtype=torch.int32)
    )

    # 3. CUDA Graph capture path fills seq_lens and usedk with 1 without host sync.
    cam_capture = _make_real_common_attn_metadata(
        query_starts=[0, 1, 2],
        seq_lens=[32, 64],
        num_blocks_per_req=16,
        seq_lens_cpu_upper_bound=[32, 64],
        max_seq_len=512,
    )
    md_capture = builder.build_for_cudagraph_capture(cam_capture)
    assert md_capture.fa4_frontend is builder.fa4_graph[2]
    assert torch.equal(md_capture.seq_lens, torch.tensor([1, 1], dtype=torch.int32))
    assert torch.equal(md_capture.fa4_frontend.usedk, torch.tensor([1, 1], dtype=torch.int32))

    # 4. Fallback when seq_lens_cpu_upper_bound is None or speculative_config is set.
    monkeypatch.setattr(torch.Tensor, "cpu", orig_tensor_cpu)
    cam_no_ub = _make_real_common_attn_metadata(
        query_starts=[0, 4, 9],
        seq_lens=[12, 20],
        num_blocks_per_req=16,
        seq_lens_cpu_upper_bound=None,
    )
    md_no_ub = builder.build(0, cam_no_ub)
    assert md_no_ub.fa4_frontend.lengths == (12, 20)

    builder.vllm_config.speculative_config = object()
    cam_spec = _make_real_common_attn_metadata(
        query_starts=[0, 4, 9],
        seq_lens=[12, 20],
        num_blocks_per_req=16,
        seq_lens_cpu_upper_bound=[99, 99],
    )
    md_spec = builder.build(0, cam_spec)
    assert md_spec.fa4_frontend.lengths == (12, 20)


def test_gemma4_swa_builder_real_vllm032_common_attention_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from vllm.platforms import current_platform

    from invariant_kernel.integrations.vllm.backends.swa import (
        BatchInvariantSwaMetadata,
        BatchInvariantSwaMetadataBuilder,
    )

    monkeypatch.setattr(current_platform, "is_device_capability", lambda _cap: False)

    vllm_config = _make_vllm_config(num_heads_q=16, num_heads_kv=8, head_size=256, max_model_len=512)
    kv_spec = SimpleNamespace(block_size=16, num_kv_heads=8, head_size=256)
    builder = BatchInvariantSwaMetadataBuilder(
        kv_spec, ["model.layers.0.self_attn.attn"], vllm_config, torch.device("cpu")
    )

    mm_ranges = {0: [(1, 8)]}
    cam_prefill = _make_real_common_attn_metadata(
        query_starts=[0, 11, 27],
        seq_lens=[45, 16],
        num_blocks_per_req=32,
        seq_lens_cpu_upper_bound=[45, 16],
        mm_req_doc_ranges=mm_ranges,
    )
    assert not hasattr(cam_prefill, "seq_lens_cpu")

    md_prefill = builder.build(0, cam_prefill)
    assert isinstance(md_prefill, BatchInvariantSwaMetadata)
    assert md_prefill.num_actual_tokens == 27
    assert md_prefill.max_query_len == 16
    assert md_prefill.max_seq_len == 45
    assert md_prefill.mm_prefix_range_tensor is None
    assert cam_prefill.mm_req_doc_ranges == mm_ranges
    assert torch.equal(md_prefill.seq_lens, torch.tensor([45, 16], dtype=torch.int32))

    cam_capture = _make_real_common_attn_metadata(
        query_starts=[0, 1, 2],
        seq_lens=[32, 64],
        num_blocks_per_req=32,
        seq_lens_cpu_upper_bound=[32, 64],
        max_seq_len=512,
    )
    md_capture = builder.build_for_cudagraph_capture(cam_capture)
    assert isinstance(md_capture, BatchInvariantSwaMetadata)
    assert torch.equal(md_capture.seq_lens, torch.tensor([1, 1], dtype=torch.int32))


def test_invariant_triton_backends_declare_vllm032_nhd_kv_cache_layout() -> None:
    pytest.importorskip("vllm")
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
    from vllm.v1.kv_cache_interface import KVCacheLayout

    from invariant_kernel.integrations.vllm.backends.full import (
        BatchInvariantAttentionBackend,
    )
    from invariant_kernel.integrations.vllm.backends.qwen35 import (
        Qwen35AttentionBackend,
    )
    from invariant_kernel.integrations.vllm.backends.swa import (
        BatchInvariantSwaBackend,
    )

    backends = (
        BatchInvariantAttentionBackend,
        BatchInvariantSwaBackend,
        Qwen35AttentionBackend,
    )
    for backend in backends:
        assert backend.supported_kv_cache_layouts() == (KVCacheLayout.LBNHC,)
    assert get_supported_kv_cache_layouts(backends) == [KVCacheLayout.LBNHC]


def test_bench_vllm_standalone_defaults_worker_multiproc_method_to_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools import bench_vllm_standalone as bench

    # 1. Subprocess runner injects VLLM_WORKER_MULTIPROC_METHOD=spawn by default
    #    and preserves an explicit non-empty caller override.
    captured_envs: list[dict[str, str]] = []

    def _fake_subprocess_run(cmd, *, env, capture_output, text, check):
        del capture_output, text, check
        captured_envs.append(dict(env))
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.write_text(json.dumps({"schema_version": 1, "status": "ok"}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)
    parser = bench.build_parser()
    args = parser.parse_args(["--model-profile", "gemma4", "--arm", "invariant"])
    case = {"case_id": "bs4_p32_g8", "batch_size": 4, "prompt_len": 32, "gen_len": 8, "max_model_len": 256}

    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    res = bench._run_arm_case_subprocess(
        args, arm_label="invariant", case=case, cuda_visible_devices="0", check_zero_ulp=False
    )
    assert res["status"] == "ok"
    assert captured_envs[-1]["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "")
    bench._run_arm_case_subprocess(
        args, arm_label="invariant", case=case, cuda_visible_devices="0", check_zero_ulp=False
    )
    assert captured_envs[-1]["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    bench._run_arm_case_subprocess(
        args, arm_label="invariant", case=case, cuda_visible_devices="0", check_zero_ulp=False
    )
    assert captured_envs[-1]["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"

    # 2. main() sets VLLM_WORKER_MULTIPROC_METHOD=spawn before CUDA init in single-process mode,
    #    and leaves os.environ untouched during --dry-run.
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    rc_dry = bench.main(["--model-profile", "gemma4", "--arm", "invariant", "--dry-run"])
    assert rc_dry == 0
    assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ

    seen_in_run: list[str | None] = []

    def _fake_run_benchmark(_args):
        seen_in_run.append(os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"))
        return {
            "schema_version": 1,
            "status": "ok",
            "arm": "invariant",
            "model": "/tmp/gemma4",
            "model_profile": "gemma4",
            "engine_kwargs": {
                "tensor_parallel_size": 1,
                "max_model_len": 256,
                "compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE"},
            },
        }

    monkeypatch.setattr(bench, "run_benchmark", _fake_run_benchmark)
    rc_live = bench.main(["--model-profile", "gemma4", "--arm", "invariant"])
    assert rc_live == 0
    assert seen_in_run == ["spawn"]
