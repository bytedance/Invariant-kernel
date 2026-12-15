# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for V2 sampler fail-closed symmetry, Qwen3.8 linear canonicalization, and dummy output buffers."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def test_invariant_v2_sampler_fails_closed_symmetrically_with_prompt_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """InvariantV2Sampler and compute_invariant_v2_* fail closed on non-SM100 or mismatched vocab."""
    import importlib.util

    from invariant_kernel.integrations.vllm import sampling_v2
    from invariant_kernel.kernels.common import arch

    if importlib.util.find_spec("vllm") is None:
        fake_vllm = ModuleType("vllm")
        fake_cfg_model = ModuleType("vllm.config.model")
        fake_cfg_model.PROCESSED_LOGPROBS_MODES = ("processed_logprobs", "processed_logits")
        fake_outputs = ModuleType("vllm.v1.outputs")
        fake_outputs.LogprobsTensors = SimpleNamespace
        fake_ib = ModuleType("vllm.v1.worker.gpu.input_batch")
        fake_ib.get_num_sampled_and_rejected = lambda *_a, **_k: (None, None)
        fake_metrics = ModuleType("vllm.v1.worker.gpu.metrics.logits")
        fake_metrics.get_num_nans = lambda *_a, **_k: None
        fake_out = ModuleType("vllm.v1.worker.gpu.sample.output")
        fake_out.SamplerOutput = SimpleNamespace
        fake_out.SamplingMaskTensors = SimpleNamespace
        fake_lp = ModuleType("vllm.v1.worker.gpu.sample.logprob")
        fake_lp._fill_logprob_token_ids_kernel = None
        fake_lp._ranks_kernel = None
        fake_plp = ModuleType("vllm.v1.worker.gpu.sample.prompt_logprob")
        fake_plp.CHUNK_SIZE = 256
        for name, mod in (
            ("vllm", fake_vllm),
            ("vllm.config", ModuleType("vllm.config")),
            ("vllm.config.model", fake_cfg_model),
            ("vllm.v1", ModuleType("vllm.v1")),
            ("vllm.v1.outputs", fake_outputs),
            ("vllm.v1.worker", ModuleType("vllm.v1.worker")),
            ("vllm.v1.worker.gpu", ModuleType("vllm.v1.worker.gpu")),
            ("vllm.v1.worker.gpu.input_batch", fake_ib),
            ("vllm.v1.worker.gpu.metrics", ModuleType("vllm.v1.worker.gpu.metrics")),
            ("vllm.v1.worker.gpu.metrics.logits", fake_metrics),
            ("vllm.v1.worker.gpu.sample", ModuleType("vllm.v1.worker.gpu.sample")),
            ("vllm.v1.worker.gpu.sample.output", fake_out),
            ("vllm.v1.worker.gpu.sample.logprob", fake_lp),
            ("vllm.v1.worker.gpu.sample.prompt_logprob", fake_plp),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    cfg = sampling_v2.QWEN38_V2_SAMPLER_CONFIG

    # 1. Default strict_0ulp=True fails closed on CPU (non-SM100) even with matching vocab.
    cpu_logits = torch.zeros((2, cfg.vocab_size), dtype=torch.float32)
    cpu_ids = torch.tensor([[1], [2]], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="0-ULP"):
        sampling_v2.compute_invariant_v2_token_logprobs(cpu_logits, cpu_ids, config=cfg)
    with pytest.raises(RuntimeError, match="0-ULP"):
        sampling_v2.compute_invariant_v2_topk_scores(
            cpu_logits, 0, torch.tensor([1, 2], dtype=torch.int64), config=cfg
        )

    # 2. Default strict_0ulp=True fails closed on SM100 CUDA when vocab_size mismatches config.
    monkeypatch.setattr(arch, "is_sm100", lambda _dev=None: True)
    bad_vocab_logits = _as_fake_cuda(torch.zeros((2, 128), dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="0-ULP"):
        sampling_v2.compute_invariant_v2_token_logprobs(
            bad_vocab_logits, cpu_ids, config=cfg
        )

    # 3. InvariantV2Sampler.__call__ and InvariantV2PromptLogprobsWorker fail closed symmetrically.
    def _make_sampler_and_worker():
        base_sampler = SimpleNamespace(
            use_flashinfer=False,
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(np=np.ones(4, dtype=np.float32), gpu=None)
            ),
            compute_nans=False,
            get_logprobs_dims=lambda _idx_np: (0, 0),
            sample=lambda logits, *_args, **_kw: (
                torch.tensor([1, 2], dtype=torch.int64),
                logits,
            ),
            trace_replay_state=None,
            logprobs_mode="processed_logprobs",
            logprob_token_ids_state=None,
        )
        sampler = sampling_v2.wrap_v2_sampler(base_sampler, config=cfg)
        base_worker = SimpleNamespace(
            logprobs_mode="processed_logprobs",
            token_id_scores={
                "req0": SimpleNamespace(
                    token_ids=torch.tensor([[1], [2]], dtype=torch.int64),
                    pad=torch.tensor([[False], [False]]),
                    start=0,
                    scores=None,
                )
            },
        )
        worker = sampling_v2.wrap_v2_prompt_logprobs_worker(
            base_worker, config=cfg, sampler=sampler
        )
        return sampler, worker

    sampler_batch = SimpleNamespace(
        expanded_idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        cu_num_logits_np=np.array([0, 1, 2], dtype=np.int32),
        expanded_local_pos=torch.zeros(2, dtype=torch.int32),
        positions=torch.zeros(2, dtype=torch.int64),
        logits_indices=torch.tensor([0, 1], dtype=torch.int64),
        input_ids=torch.zeros(2, dtype=torch.int64),
        seq_lens_cpu_upper_bound=torch.tensor([4, 4], dtype=torch.int32),
    )
    prompt_batch = SimpleNamespace(
        req_ids=["req0"],
        idx_mapping_np=np.array([0], dtype=np.intp),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        prefill_len_np=np.array([2], dtype=np.int32),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
    )

    # Case A: Non-SM100 device with valid vocab_size -> both fail closed with RuntimeError.
    monkeypatch.setattr(arch, "is_sm100", lambda _dev=None: False)
    non_sm100_logits = _as_fake_cuda(torch.zeros((2, cfg.vocab_size), dtype=torch.bfloat16))
    sampler_a, worker_a = _make_sampler_and_worker()
    with pytest.raises(RuntimeError, match="Invariant V2 0-ULP logprobs for qwen38"):
        sampler_a(non_sm100_logits, sampler_batch)
    with pytest.raises(RuntimeError, match="Invariant V2 0-ULP logprobs for qwen38"):
        worker_a.compute_prompt_token_id_logprobs(
            logits_fn=lambda _h: non_sm100_logits,
            hidden_states=torch.zeros((2, 8), dtype=torch.float32),
            input_batch=prompt_batch,
            prompt_lens=np.array([3], dtype=np.int32),
        )

    # Case B: SM100 device with mismatched vocab_size -> both fail closed with RuntimeError.
    monkeypatch.setattr(arch, "is_sm100", lambda _dev=None: True)
    sampler_b, worker_b = _make_sampler_and_worker()
    with pytest.raises(RuntimeError, match="vocab_size=128"):
        sampler_b(bad_vocab_logits, sampler_batch)
    with pytest.raises(RuntimeError, match="vocab_size=128"):
        worker_b.compute_prompt_token_id_logprobs(
            logits_fn=lambda _h: bad_vocab_logits,
            hidden_states=torch.zeros((2, 8), dtype=torch.float32),
            input_batch=prompt_batch,
            prompt_lens=np.array([3], dtype=np.int32),
        )


def test_qwen38_linear_configs_eager_and_compiled_canonicalization_symmetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eager and compiled Qwen3.8 SM100 linear paths canonicalize non-contiguous/unaligned tensors without stock fallback."""
    from invariant_kernel.integrations.vllm.qwen3_8 import linear_configs as q38_lc

    fallback_calls: list[str] = []
    kernel_calls: list[tuple[bool, bool, int, int]] = []

    class FakeLinearMethod:
        def apply(self, layer, x, bias=None):
            fallback_calls.append("orig_linear_apply")
            return x.new_zeros((*x.shape[:-1], layer.weight.shape[0]))

    class FakeEmbedMethod:
        def apply(self, layer, x, bias=None):
            fallback_calls.append("orig_embed_apply")
            return x.new_zeros((*x.shape[:-1], layer.weight.shape[0]))

    fake_vllm = ModuleType("vllm")
    fake_envs = ModuleType("vllm.envs")
    fake_envs.VLLM_BATCH_INVARIANT = True
    fake_vllm.envs = fake_envs
    fake_linear_mod = ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.UnquantizedLinearMethod = FakeLinearMethod
    fake_embed_mod = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    fake_embed_mod.UnquantizedEmbeddingMethod = FakeEmbedMethod

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", fake_linear_mod)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.vocab_parallel_embedding", fake_embed_mod
    )
    monkeypatch.setattr(q38_lc, "_SM100_DISPATCH_INSTALLED", False)
    monkeypatch.setattr(q38_lc, "_SM100_DEVICE", False)
    monkeypatch.setattr(q38_lc, "is_sm100", lambda _dev=None: True)

    def _fake_sm100_gemm(x_2d: torch.Tensor, w_2d: torch.Tensor, out: torch.Tensor) -> None:
        assert x_2d.ndim == 2 and w_2d.ndim == 2
        assert x_2d.is_contiguous() and (x_2d.data_ptr() & 15) == 0
        assert w_2d.is_contiguous() and (w_2d.data_ptr() & 15) == 0
        kernel_calls.append(
            (
                x_2d.is_contiguous(),
                w_2d.is_contiguous(),
                x_2d.data_ptr() & 15,
                w_2d.data_ptr() & 15,
            )
        )
        out.copy_((x_2d.float() @ w_2d.float().t()).to(torch.bfloat16))

    monkeypatch.setattr(q38_lc, "run_qwen38_vllm_sm100_linear_into", _fake_sm100_gemm)
    assert q38_lc._install_qwen38_sm100_vllm_linear_dispatch() is True
    assert q38_lc._SM100_DEVICE is True

    n, k = 24, 2560  # Supported Qwen3.8 GDN in_proj_ba shape in QWEN38_VLLM_SM100_SHAPES
    assert (n, k) in q38_lc.QWEN4_VLLM_SM100_SHAPES

    torch.manual_seed(0)
    # 1. Non-contiguous transposed weight + non-contiguous 3D activation.
    w_transposed_src = torch.randn((k, n), dtype=torch.bfloat16)
    w_noncontig = _as_fake_cuda(w_transposed_src.t())
    assert not w_noncontig.is_contiguous()

    x_3d_src = torch.randn((4, 2, k), dtype=torch.bfloat16)
    x_noncontig = _as_fake_cuda(x_3d_src.transpose(0, 1))
    assert not x_noncontig.is_contiguous() and x_noncontig.shape == (2, 4, k)

    # 2. Contiguous but 16B-unaligned (+2B offset) weight and activation slices.
    raw_w = torch.randn((1 + n * k,), dtype=torch.bfloat16)
    w_unaligned = _as_fake_cuda(raw_w[1 : 1 + n * k].view(n, k))
    assert w_unaligned.is_contiguous() and (w_unaligned.data_ptr() & 15) != 0

    raw_x = torch.randn((1 + 6 * k,), dtype=torch.bfloat16)
    x_unaligned = _as_fake_cuda(raw_x[1 : 1 + 6 * k].view(6, k))
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() & 15) != 0

    lm = FakeLinearMethod()
    for x_case, w_case in ((x_noncontig, w_noncontig), (x_unaligned, w_unaligned)):
        layer = SimpleNamespace(weight=w_case)

        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
        monkeypatch.setattr(q38_lc, "is_sm100", lambda _dev=None: True)
        out_eager = lm.apply(layer, x_case, None)

        # Under is_compiling(), is_sm100(x.device) must not be queried dynamically.
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        monkeypatch.setattr(
            q38_lc,
            "is_sm100",
            lambda _dev=None: (_ for _ in ()).throw(
                AssertionError("is_sm100 queried during compile")
            ),
        )
        out_compiled = lm.apply(layer, x_case, None)

        assert out_eager.shape == (*x_case.shape[:-1], n)
        assert torch.equal(out_eager, out_compiled)

    assert fallback_calls == []
    assert len(kernel_calls) == 4
    assert all(call == (True, True, 0, 0) for call in kernel_calls)


def test_get_dummy_out_buf_distinct_from_inputs_and_used_in_hier_scatter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_dummy_out_buf returns a cached 1-element scratch distinct from read-only inputs."""
    from invariant_kernel.kernels.common import dummy_buf
    from invariant_kernel.kernels.common.moe import ep_hier_all2all

    topk_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)
    node_tok_inv = torch.full((2, 2), -1, dtype=torch.int32)

    buf_i32 = dummy_buf.get_dummy_out_buf("cpu", torch.int32)
    buf_f32 = dummy_buf.get_dummy_out_buf("cpu", torch.float32)
    assert buf_i32.shape == (1,) and buf_i32.dtype == torch.int32
    assert buf_f32.shape == (1,) and buf_f32.dtype == torch.float32
    assert dummy_buf.get_dummy_out_buf(torch.device("cpu"), torch.int32) is buf_i32
    assert dummy_buf.get_dummy_out_buf(torch.device("cpu"), torch.float32) is buf_f32
    assert buf_i32.data_ptr() != buf_f32.data_ptr()
    assert buf_i32.data_ptr() != node_tok_inv.data_ptr()
    assert buf_f32.data_ptr() != topk_weights.data_ptr()

    # Writing to dummy scratch never mutates read-only inputs.
    w_before = topk_weights.clone()
    inv_before = node_tok_inv.clone()
    buf_i32.fill_(999)
    buf_f32.fill_(123.0)
    assert torch.equal(topk_weights, w_before)
    assert torch.equal(node_tok_inv, inv_before)

    # Verify _hier_dispatch_level1 passes dummy buffers (never topk_weights or node_tok_inv)
    # for disabled c_self == 0 / n_remote_send == 0 output slots.
    scatter_ptrs: list[tuple[int, ...]] = []

    class _FakeGridKernel:
        def __init__(self, fn):
            self._fn = fn

        def __getitem__(self, _grid):
            return self._fn

    monkeypatch.setattr(
        ep_hier_all2all,
        "_hier_node_dedup_hist_kernel",
        _FakeGridKernel(lambda *args, **kwargs: None),
    )

    def _fake_scan(_ttc, _tsc, meta_cnt_send_flat, remote_starts, *_args, **_kwargs):
        # Node 0 (my_node=0) has c_self=0; Node 1 has 0 remote sends too (c_self=0, n_remote_send=0).
        meta_cnt_send_flat.zero_()
        remote_starts.zero_()

    monkeypatch.setattr(
        ep_hier_all2all,
        "_hier_node_dedup_scan_kernel",
        _FakeGridKernel(_fake_scan),
    )

    def _fake_scatter(
        _ids,
        w_flat,
        _excl,
        _rem_starts,
        self_tok_ids_arg,
        remote_tok_ids_arg,
        ids_self_arg,
        wts_self_arg,
        meta_rem_i32_arg,
        meta_rem_f32_arg,
        node_tok_inv_arg,
        *_args,
        **_kwargs,
    ):
        disabled = (
            self_tok_ids_arg,
            remote_tok_ids_arg,
            ids_self_arg,
            wts_self_arg,
            meta_rem_i32_arg,
            meta_rem_f32_arg,
        )
        for slot in disabled:
            assert slot.numel() == 1
            assert slot.data_ptr() != w_flat.data_ptr()
            assert slot.data_ptr() != node_tok_inv_arg.data_ptr()
        scatter_ptrs.append(tuple(s.data_ptr() for s in disabled))

    monkeypatch.setattr(
        ep_hier_all2all,
        "_hier_node_dedup_scatter_kernel",
        _FakeGridKernel(_fake_scatter),
    )
    monkeypatch.setattr(
        ep_hier_all2all.dist,
        "all_to_all_single",
        lambda out_t, in_t, **_kw: out_t.copy_(in_t) if out_t.numel() == in_t.numel() else None,
    )

    fake_ctx = SimpleNamespace(
        num_nodes=2,
        node_id=0,
        local_ep_size=4,
        ep_size=8,
        rail_pg=None,
    )
    hidden = torch.ones((2, 16), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[-1, -1], [-1, -1]], dtype=torch.int32)
    ep_hier_all2all._hier_dispatch_level1(
        fake_ctx, hidden, topk_weights, topk_ids, local_experts=2
    )
    assert len(scatter_ptrs) == 1
    assert scatter_ptrs[0] == (
        buf_i32.data_ptr(),
        buf_i32.data_ptr(),
        buf_i32.data_ptr(),
        buf_f32.data_ptr(),
        buf_i32.data_ptr(),
        buf_f32.data_ptr(),
    )


def test_cute_fused_gdr_bwd_sm100_accepts_noncontiguous_inputs_and_rejects_strided_dg_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cute_fused_gdr_bwd_sm100 reshapes non-contiguous inputs safely and guards writable dg_pre/db_f."""
    try:
        from invariant_kernel.kernels.gdn.cute_bwd import fused_bwd
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("cutlass"):
            return
        raise

    captured: list[tuple[torch.Tensor, ...]] = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(
        fused_bwd,
        "_get_h0_dummy",
        lambda dev, H: torch.zeros((1, H, 128, 128), dtype=torch.float32, device=dev),
    )
    monkeypatch.setattr(
        fused_bwd,
        "_get_rstd_dummy",
        lambda dev, Hg: torch.zeros((1, Hg), dtype=torch.float32, device=dev),
    )
    monkeypatch.setattr(
        fused_bwd,
        "_compile_cute_fused_bwd",
        lambda *_a, **_k: (lambda _n_part, *tensors: captured.append(tensors)),
    )

    T, Hg, H = 4, 2, 4
    qn = torch.randn((128, T, Hg), dtype=torch.bfloat16).permute(1, 2, 0)
    kn = torch.randn((128, T, Hg), dtype=torch.bfloat16).permute(1, 2, 0)
    v_bf16 = torch.randn((T, H, 128), dtype=torch.bfloat16)
    do_bf16 = torch.randn((128, T, H), dtype=torch.bfloat16).permute(1, 2, 0)
    A_r = torch.randn((64, T, H), dtype=torch.bfloat16).permute(1, 2, 0)
    g_cs = torch.randn((H, T), dtype=torch.float32).t()
    beta_bf16 = torch.randn((H, T), dtype=torch.bfloat16).t()
    q_rstd = torch.randn((Hg, T), dtype=torch.float32).t()
    k_rstd = torch.randn((Hg, T), dtype=torch.float32).t()
    assert not do_bf16.is_contiguous() and not qn.is_contiguous() and not g_cs.is_contiguous()

    h = torch.zeros((1, H, 128, 128), dtype=torch.bfloat16)
    cp_cu = torch.tensor([0, T], dtype=torch.int32)
    cp_off = torch.tensor([0, 1], dtype=torch.int64)
    dq_out = torch.empty((T, Hg, 128), dtype=torch.bfloat16)
    dk_out = torch.empty((T, Hg, 128), dtype=torch.bfloat16)
    dv_out = torch.empty((T, H, 128), dtype=torch.bfloat16)
    dg_pre = torch.empty((1, T, H), dtype=torch.float32)
    db_f = torch.empty((1, T, H), dtype=torch.float32)

    fused_bwd.cute_fused_gdr_bwd_sm100(
        qn,
        kn,
        v_bf16,
        do_bf16,
        A_r,
        g_cs,
        beta_bf16,
        h,
        cp_cu,
        cp_off,
        None,
        dq_out,
        dk_out,
        dv_out,
        dg_pre,
        db_f,
        n_part=1,
        Hg=Hg,
        H=H,
        has_dht=False,
        scale=0.125,
        grouped_qk=True,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
    )
    assert len(captured) == 1

    # Non-contiguous writable dg_pre must fail fast instead of silently writing to a temporary copy.
    strided_dg = torch.empty((H, T), dtype=torch.float32).t()
    with pytest.raises(ValueError, match="dg_pre"):
        fused_bwd.cute_fused_gdr_bwd_sm100(
            qn,
            kn,
            v_bf16,
            do_bf16,
            A_r,
            g_cs,
            beta_bf16,
            h,
            cp_cu,
            cp_off,
            None,
            dq_out,
            dk_out,
            dv_out,
            strided_dg,
            db_f,
            n_part=1,
            Hg=Hg,
            H=H,
            has_dht=False,
            scale=0.125,
            grouped_qk=True,
        )


def test_qwen35_v2_runner_load_model_wires_prompt_logprobs_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_install_v2_runner_hooks wraps Qwen3.5 sampler + prompt_logprobs_worker on load_model."""
    from invariant_kernel.integrations.vllm import sampling_v2
    from invariant_kernel.integrations.vllm.qwen3_5 import (
        native_gdn as q35_native,
        sampling as q35_sampling,
    )

    class _FakeRunner:
        def load_model(self):
            return "loaded"

        def profile_run(self):
            return None

        def profile_cudagraph_memory(self):
            return 0

        def initialize_kv_cache(self):
            return None

        def execute_model(self, _sched):
            return None

        def shutdown(self):
            return None

    monkeypatch.setattr(q35_native, "_sampler_enabled", True)
    q35_native._install_v2_runner_hooks(_FakeRunner)

    def _make_base_sampler():
        added = []
        return SimpleNamespace(
            use_flashinfer=False,
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(np=np.ones(4, dtype=np.float32), gpu=None)
            ),
            compute_nans=False,
            get_logprobs_dims=lambda _idx_np: (0, 0),
            sample=lambda logits, *_a, **_k: (torch.tensor([1], dtype=torch.int64), logits),
            trace_replay_state=None,
            logprobs_mode="processed_logprobs",
            logprob_token_ids_state=None,
            add_request=lambda req_idx, sp: added.append((req_idx, sp)),
        )

    # 1. Qwen3.5 invariant runner: wraps both sampler and prompt_logprobs_worker, unlocking prompt_logprobs.
    runner = _FakeRunner()
    runner.model_state = SimpleNamespace(_batch_invariant_qwen35_model_state=True)
    runner.sampler = _make_base_sampler()
    runner.prompt_logprobs_worker = SimpleNamespace(logprobs_mode="processed_logprobs")
    assert runner.load_model() == "loaded"
    assert isinstance(runner.sampler, q35_sampling.Qwen35V2Sampler)
    assert isinstance(runner.prompt_logprobs_worker, sampling_v2.InvariantV2PromptLogprobsWorker)
    assert runner.prompt_logprobs_worker.config == sampling_v2.QWEN35_V2_SAMPLER_CONFIG
    assert runner.sampler._prompt_logprobs_wired is True
    runner.sampler.add_request(0, SimpleNamespace(prompt_logprobs=1, prompt_logprob_token_ids=None))
    cleared: list[str] = []
    monkeypatch.setattr(runner.sampler, "clear", lambda: cleared.append("sampler"))
    monkeypatch.setattr(runner.prompt_logprobs_worker, "clear", lambda: cleared.append("prompt"))
    runner.shutdown()
    assert cleared == ["sampler", "prompt"]

    # 2. Non-Qwen3.5 runner in the same process stays untouched.
    other = _FakeRunner()
    other.model_state = SimpleNamespace()
    raw_sampler = _make_base_sampler()
    raw_worker = SimpleNamespace(logprobs_mode="processed_logprobs")
    other.sampler = raw_sampler
    other.prompt_logprobs_worker = raw_worker
    other.load_model()
    assert other.sampler is raw_sampler and other.prompt_logprobs_worker is raw_worker

    # 3. _sampler_enabled=False leaves native sampler and prompt_logprobs_worker untouched.
    monkeypatch.setattr(q35_native, "_sampler_enabled", False)
    disabled = _FakeRunner()
    disabled.model_state = SimpleNamespace(_batch_invariant_qwen35_model_state=True)
    disabled.sampler = raw_sampler
    disabled.prompt_logprobs_worker = raw_worker
    disabled.load_model()
    assert disabled.sampler is raw_sampler and disabled.prompt_logprobs_worker is raw_worker


def test_qwen38_complete_moe_backward_dispatches_fused_sm100_vjp_and_preserves_fp32_masters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """qwen3_8._CompleteMoE.backward routes SM100 Qwen3.8 & Qwen4-35B saved-state EP=1 to fused VJPs."""
    from invariant_kernel.integrations.transformers.qwen3_8 import modeling as q38_mod
    from invariant_kernel.kernels.common.moe import sm100_swiglu_backward as swiglu_bwd

    calls: list[str] = []

    def _fake_routed_bwd(state, dy, *, needs, dw_dtype, droute_dtype, release_state):
        assert release_state is True and dy.is_contiguous() and dy.dtype is torch.bfloat16
        assert dw_dtype is torch.bfloat16 and droute_dtype is torch.float32
        calls.append(f"routed:{dy.shape[1]}")
        x, w13_b, w2_b, weights = state[:4]
        return (
            torch.ones_like(x) if needs[0] else None,
            torch.full_like(w13_b, 2.0) if needs[1] else None,
            torch.full_like(w2_b, 3.0) if needs[2] else None,
            torch.ones_like(weights, dtype=droute_dtype) if needs[3] else None,
        )

    def _fake_shared_vjp(
        x_c, gate, up, down, scalar, dy, *, need_x, need_gate, need_up, need_down, need_scalar, dx_accum=None
    ):
        assert dx_accum is not None
        calls.append(f"shared:{x_c.shape[1]}")
        return (
            (dx_accum + 1.0) if need_x else None,
            torch.ones_like(gate) if need_gate else None,
            torch.ones_like(up) if need_up else None,
            torch.ones_like(down) if need_down else None,
            torch.ones_like(scalar) if need_scalar else None,
        )

    def _fake_router_vjp(
        x_c, router, ids, droute, *, num_experts, top_k, needs_x, needs_router, dx_accum=None
    ):
        assert dx_accum is not None and droute.dtype is torch.float32
        calls.append(f"router:{num_experts}:{top_k}")
        return (
            (dx_accum + 1.0) if needs_x else None,
            torch.ones_like(router) if needs_router else None,
        )

    monkeypatch.setattr(swiglu_bwd, "sm100_swiglu_moe_backward_from_state", _fake_routed_bwd)
    monkeypatch.setattr(q38_mod, "shared_expert_vjp_sm100", _fake_shared_vjp)
    monkeypatch.setattr(q38_mod, "router_softmax_vjp_sm100", _fake_router_vjp)
    monkeypatch.setattr(q38_mod, "is_sm100", lambda _dev=None: True)
    monkeypatch.setattr(
        q38_mod,
        "qwen38_moe_vjp",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected fallback to qwen38_moe_vjp")),
    )

    for hidden, num_e, top_k, inter in ((2560, 512, 10, 640), (2048, 256, 8, 512)):
        rows = 6
        x_flat = _as_fake_cuda(torch.zeros((rows, hidden), dtype=torch.bfloat16))
        w13_b = _as_fake_cuda(torch.zeros((num_e, 2 * inter, hidden), dtype=torch.bfloat16))
        w2_b = _as_fake_cuda(torch.zeros((num_e, hidden, inter), dtype=torch.bfloat16))
        weights = _as_fake_cuda(torch.zeros((rows, top_k), dtype=torch.float32))
        router = _as_fake_cuda(torch.zeros((num_e, hidden), dtype=torch.float32))
        sg = _as_fake_cuda(torch.zeros((inter, hidden), dtype=torch.float32))
        su = _as_fake_cuda(torch.zeros((inter, hidden), dtype=torch.float32))
        sd = _as_fake_cuda(torch.zeros((hidden, inter), dtype=torch.float32))
        ss = _as_fake_cuda(torch.zeros((1, hidden), dtype=torch.float32))
        ids = _as_fake_cuda(torch.zeros((rows, top_k), dtype=torch.int32))
        routed_tail = [_as_fake_cuda(torch.zeros((1,), dtype=torch.int32)) for _ in range(6)]
        ctx = SimpleNamespace(
            has_routed_state=True,
            input_shape=(2, 3, hidden),
            input_dtype=torch.bfloat16,
            w13_dtype=torch.float32,
            w2_dtype=torch.float32,
            expert_offset=0,
            needs_input_grad=(True,) * 8 + (False,),
            saved_tensors=(router, sg, su, sd, ss, ids, x_flat, w13_b, w2_b, weights, *routed_tail),
        )
        # Non-contiguous 3D upstream gradient to verify safe .reshape(...) handling.
        grad_noncontig = _as_fake_cuda(
            torch.ones((3, 2, hidden), dtype=torch.bfloat16).transpose(0, 1)
        )
        assert not grad_noncontig.is_contiguous()
        grads = q38_mod._CompleteMoE.backward(ctx, grad_noncontig)
        assert len(grads) == 9 and grads[8] is None
        assert grads[0].shape == (2, 3, hidden) and grads[0].dtype is torch.bfloat16
        assert torch.all(torch.Tensor.eq(grads[0], 3.0))
        for g in grads[1:8]:
            assert g is not None and g.dtype is torch.float32

    assert calls == [
        "routed:2560",
        "shared:2560",
        "router:512:10",
        "routed:2048",
        "shared:2048",
        "router:256:8",
    ]

    # Off-SM100 cleanly falls back to qwen38_moe_vjp.
    fallback_hits = []
    monkeypatch.setattr(q38_mod, "is_sm100", lambda _dev=None: False)
    monkeypatch.setattr(
        q38_mod,
        "qwen38_moe_vjp",
        lambda saved, needs, *_a, **_k: (
            fallback_hits.append(True),
            tuple(torch.zeros_like(t) if n else None for t, n in zip(saved, needs, strict=True)),
        )[1],
    )
    off_grads = q38_mod._CompleteMoE.backward(ctx, grad_noncontig)
    assert fallback_hits == [True]
    assert off_grads[2].dtype is torch.float32 and off_grads[3].dtype is torch.float32
