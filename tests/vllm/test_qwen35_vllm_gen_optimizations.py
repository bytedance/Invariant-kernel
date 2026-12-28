# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-ULP verification for vLLM Qwen3.5 gen optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


from _shared.numerics import diff_bits as _diff_bits
from _shared.cuda import require_sm100

@pytest.mark.stack
def test_qwen35_builder_uses_seq_lens_cpu_upper_bound_without_cpu_sync(monkeypatch) -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.backends import qwen35 as q35_backend
    from invariant_kernel.integrations.vllm.backends._triton_base import (
        BatchInvariantTritonMetadataBuilder,
    )

    recorded: list[torch.Tensor] = []

    class _FailOnCpuTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data

        def __getitem__(self, item):
            return _FailOnCpuTensor(self._data[item])

        def cpu(self):
            raise AssertionError("seq_lens.cpu() sync should not be called")

    class _FakeFrontend:
        use_cuda_graph = False

        @staticmethod
        def plan(_q_start, _block_table, *, seq_lens_cpu, seq_lens):
            recorded.append(seq_lens_cpu.clone())

    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

    monkeypatch.setattr(
        BatchInvariantTritonMetadataBuilder,
        "build",
        lambda self, common_prefix_len, common_attn_metadata, fast_build=False: TritonAttentionMetadata(
            num_actual_tokens=common_attn_metadata.num_reqs,
            max_query_len=1,
            query_start_loc=None,
            max_seq_len=1,
            seq_lens=common_attn_metadata.seq_lens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=None,
            seq_threshold_3D=0,
            num_par_softmax_segments=16,
            softmax_segm_output=None,
            softmax_segm_max=None,
            softmax_segm_expsum=None,
            causal=True,
        ),
    )

    builder = object.__new__(q35_backend.Qwen35AttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(speculative_config=None)
    builder.decode_cudagraph_enabled = False
    builder.max_num_reqs = 128
    builder.dynamic_frontend = _FakeFrontend()

    upper_bound = torch.tensor([11, 22, 33, 0], dtype=torch.int32)
    device_seq_lens = _FailOnCpuTensor(torch.tensor([11, 22, 33, 0], dtype=torch.int32))
    cam = SimpleNamespace(
        causal=True,
        num_reqs=3,
        seq_lens_cpu_upper_bound=upper_bound,
        seq_lens=device_seq_lens,
        query_start_loc_cpu=torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32),
        block_table_tensor=torch.zeros((3, 4), dtype=torch.int32),
    )

    md = builder.build(0, cam)
    assert md.frontend is builder.dynamic_frontend
    assert len(recorded) == 1
    assert torch.equal(recorded[0], torch.tensor([11, 22, 33], dtype=torch.int32))

    # When speculative_config is set, seq_lens_cpu_upper_bound is optimistic and must not be used.
    builder.vllm_config = SimpleNamespace(speculative_config=object())
    cam_spec = SimpleNamespace(
        causal=True,
        num_reqs=2,
        seq_lens_cpu_upper_bound=torch.tensor([99, 99], dtype=torch.int32),
        seq_lens=torch.tensor([17, 19], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        block_table_tensor=torch.zeros((2, 4), dtype=torch.int32),
    )
    builder.build(0, cam_spec)
    assert torch.equal(recorded[1], torch.tensor([17, 19], dtype=torch.int32))


def test_qwen35_attention_workspace_formula_scales_for_b512_long_context_cpu() -> None:
    """Dependency-free CPU check: B=512 at 256K exceeds the 3 GiB default workspace cap."""
    from invariant_kernel.kernels.qwen35.attention import (
        QWEN35_ATTENTION_WORKSPACE_BYTES,
        qwen35_attention_workspace_bytes,
    )

    ws_b512_256k = qwen35_attention_workspace_bytes(batch=512, kv_capacity=262144)
    assert ws_b512_256k == 4_311_744_512
    assert ws_b512_256k > QWEN35_ATTENTION_WORKSPACE_BYTES


@pytest.mark.stack
def test_qwen35_attention_workspace_scales_dynamically_for_b512_long_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B=384/512 at long max_model_len dynamically sizes workspace strictly from max_num_seqs & kv_capacity."""
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.backends import qwen35 as q35_backend
    from invariant_kernel.integrations.vllm.backends._triton_base import (
        BatchInvariantTritonMetadataBuilder,
    )
    from invariant_kernel.integrations.vllm.backends.qwen35_fa4 import (
        Qwen35FA4PagedAttention,
    )
    from invariant_kernel.kernels.qwen35.attention import (
        QWEN35_ATTENTION_WORKSPACE_BYTES,
        qwen35_attention_workspace_bytes,
    )

    ws_b512_256k = qwen35_attention_workspace_bytes(batch=512, kv_capacity=262144)
    assert ws_b512_256k == 4_311_744_512
    assert ws_b512_256k > QWEN35_ATTENTION_WORKSPACE_BYTES

    # Qwen35AttentionMetadataBuilder sizes workspace directly from max_num_seqs & kv_capacity,
    # regardless of larger prefill capture_sizes, smaller capture_sizes, or missing compilation_config.
    for comp_cfg in (
        SimpleNamespace(cudagraph_capture_sizes=[1, 64, 256, 384, 512, 1024, 2048]),
        SimpleNamespace(cudagraph_capture_sizes=[1, 2]),
        None,
    ):
        fake_vllm_cfg = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=512, max_num_batched_tokens=16384),
            model_config=SimpleNamespace(max_model_len=262144),
            compilation_config=comp_cfg,
        )

        def _fake_super_init(self, *args, _cfg=fake_vllm_cfg, **kwargs):
            del args, kwargs
            self.block_size = 64
            self.device = torch.device("meta")
            self.vllm_config = _cfg

        monkeypatch.setattr(BatchInvariantTritonMetadataBuilder, "__init__", _fake_super_init)
        builder = q35_backend.Qwen35AttentionMetadataBuilder()
        assert builder.kv_capacity == 262144
        assert builder.workspace_bytes == ws_b512_256k
        assert builder.workspace.numel() == ws_b512_256k

    # Direct Qwen35FA4PagedAttention graph construction without pre-allocated workspace also auto-sizes.
    graph_fe = Qwen35FA4PagedAttention(
        torch.device("meta"),
        64,
        use_cuda_graph=True,
        max_num_tokens=512,
        kv_capacity=262144,
    )
    assert graph_fe.workspace.numel() == ws_b512_256k


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.parametrize("prefill_pos", ["first", "middle"])
def test_qwen35_fa4_mixed_prefill_decode_zero_ulp(prefill_pos: str) -> None:
    require_sm100("Qwen3.5 vLLM gen GPU tests require SM100/B200")
    from invariant_kernel.integrations.vllm.backends.qwen35_fa4 import (
        Qwen35FA4PagedAttention,
    )

    device = torch.device("cuda")
    torch.manual_seed(3501 if prefill_pos == "first" else 3502)

    num_decodes = 95
    prefill_q = 256
    prefill_kv = 512
    # Distinct decode lengths spanning >32 distinct 64-token page counts.
    decode_kvs = [70 + i * 32 for i in range(num_decodes)]

    if prefill_pos == "first":
        qlens = [prefill_q] + [1] * num_decodes
        kv_lens = [prefill_kv] + decode_kvs
    else:
        qlens = [1] * 40 + [prefill_q] + [1] * (num_decodes - 40)
        kv_lens = decode_kvs[:40] + [prefill_kv] + decode_kvs[40:]

    starts = [0]
    for q in qlens:
        starts.append(starts[-1] + q)
    total_q = starts[-1]
    batch = len(qlens)

    pages_per_req = [(k + 63) // 64 for k in kv_lens]
    max_pages = max(pages_per_req)
    total_pages = sum(pages_per_req) + 8
    perm = torch.randperm(total_pages, dtype=torch.int32, device=device)

    k_cache = torch.randn(total_pages, 64, 2, 256, device=device, dtype=torch.bfloat16) * 0.5
    v_cache = torch.randn(total_pages, 64, 2, 256, device=device, dtype=torch.bfloat16) * 0.5
    block_table = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
    cursor = 0
    for r, n_pg in enumerate(pages_per_req):
        block_table[r, :n_pg] = perm[cursor : cursor + n_pg]
        cursor += n_pg

    query = torch.randn(total_q, 16, 256, device=device, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(total_q, 16, 256, device=device, dtype=torch.bfloat16) * 0.5

    cu_cpu = torch.tensor(starts, dtype=torch.int32)
    lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    lens_gpu = lens_cpu.to(device=device)

    # Row-by-row reference (1 request per plan/run).
    ref_frontend = Qwen35FA4PagedAttention(device, 64)
    ref_out = torch.empty_like(query)
    ref_lse = torch.empty((total_q, 16), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for r, (s, e, klen) in enumerate(zip(starts, starts[1:], kv_lens)):
            r_cu = torch.tensor([0, e - s], dtype=torch.int32)
            r_lcpu = torch.tensor([klen], dtype=torch.int32)
            r_lgpu = r_lcpu.to(device=device)
            r_pg = (klen + 63) // 64
            ref_frontend.plan(
                r_cu,
                block_table[r : r + 1, :r_pg].contiguous(),
                seq_lens_cpu=r_lcpu,
                seq_lens=r_lgpu,
            )
            _, r_state = ref_frontend.run(
                query[s:e].contiguous(),
                k_cache,
                v_cache,
                gate[s:e].contiguous(),
                output=ref_out[s:e],
                return_lse=True,
            )
            ref_lse[s:e].copy_(r_state)

        # Mixed-batch frontend under test.
        mixed_frontend = Qwen35FA4PagedAttention(device, 64)
        mixed_frontend.plan(cu_cpu, block_table, seq_lens_cpu=lens_cpu, seq_lens=lens_gpu)
        got_out = torch.empty_like(query)
        got_out2, got_lse = mixed_frontend.run(
            query, k_cache, v_cache, gate, output=got_out, return_lse=True
        )
        assert got_out2 is got_out

        got_out_nolse = torch.empty_like(query)
        _, none_lse = mixed_frontend.run(
            query, k_cache, v_cache, gate, output=got_out_nolse, return_lse=False
        )
        assert none_lse is None

        torch.cuda.synchronize()
        assert _diff_bits(got_out, ref_out) == 0
        assert _diff_bits(got_out_nolse, ref_out) == 0
        assert _diff_bits(got_lse, ref_lse) == 0
        # Verify per-shape _plans LRU cache is completely eliminated.
        assert not hasattr(ref_frontend, "_plans")
        assert not hasattr(mixed_frontend, "_plans")


def test_qwen35_v1_sampler_graph_retired_and_v2_wrapper_idempotent() -> None:
    import importlib.util
    import numpy as np

    from invariant_kernel.integrations.vllm.qwen3_5 import sampling as q35_sampling

    assert (
        importlib.util.find_spec("invariant_kernel.integrations.vllm.qwen3_5.sampling_graph")
        is None
    )
    assert not hasattr(q35_sampling, "PrebuiltParallelSampler")
    assert not hasattr(q35_sampling, "attach_runner")

    base_sampler = SimpleNamespace(
        use_flashinfer=True,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(np=np.ones(4, dtype=np.float32), gpu=None)
        ),
    )
    wrapped = q35_sampling.wrap_v2_sampler(base_sampler)
    assert isinstance(wrapped, q35_sampling.Qwen35V2Sampler)
    assert q35_sampling.wrap_v2_sampler(wrapped) is wrapped
    assert base_sampler.use_flashinfer is False


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
def test_qwen35_sampler_b96_and_b100_v2_zero_ulp() -> None:
    require_sm100("Qwen3.5 vLLM gen GPU tests require SM100/B200")
    pytest.importorskip("vllm")
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    from invariant_kernel.integrations.vllm.qwen3_5.sampling import wrap_v2_sampler
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs

    device = torch.device("cuda")
    vocab = 248320

    for batch in (96, 100):
        req_states = RequestState(
            max_num_reqs=batch,
            max_model_len=64,
            max_num_batched_tokens=batch,
            num_speculative_steps=0,
            vocab_size=vocab,
            device=device,
        )
        base_sampler = Sampler(
            vllm_config=SimpleNamespace(reasoning_config=None),
            max_num_reqs=batch,
            vocab_size=vocab,
            device=device,
            req_states=req_states,
            logprobs_mode="processed_logprobs",
        )
        sampler = wrap_v2_sampler(base_sampler)
        sp = SamplingParams(temperature=0.8, top_p=1.0, top_k=-1, seed=42, logprobs=0)
        for i in range(batch):
            req_states.add_request(
                req_id=f"req_{i}",
                prompt_len=4,
                all_token_ids=[1, 2, 3, 4],
                num_computed_tokens=4,
                max_tokens=16,
            )
            sampler.add_request(req_states.req_id_to_index[f"req_{i}"], sp)
        req_states.apply_staged_writes()
        sampler.apply_staged_writes()

        buffers = InputBuffers(max_num_reqs=batch, max_num_tokens=batch, device=device)
        input_batch = InputBatch.make_dummy(batch, batch, buffers)
        input_batch.seq_lens.fill_(5)

        torch.manual_seed(42 + batch)
        logits = torch.randn((batch, vocab), device=device, dtype=torch.bfloat16)
        logits[:, 248077:] = -float("inf")
        with torch.inference_mode():
            out = sampler(logits, input_batch)
            sampled_ids = out.sampled_token_ids.view(-1).long()
            expected_lp = qwen35_selected_logprobs(logits.float().div_(0.8), sampled_ids)
            torch.cuda.synchronize()
            assert _diff_bits(out.logprobs_tensors.logprobs[:, 0], expected_lp) == 0
        sampler.clear()
