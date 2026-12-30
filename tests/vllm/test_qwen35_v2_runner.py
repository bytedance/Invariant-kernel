# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for Qwen3.5 vLLM 0.32 V2 Model Runner integration (lifecycle + 0-ULP sampler)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native


def _make_v2_workspace(capacity: int = 4, num_pages: int = 16, block_size: int = 128, max_blocks: int = 8):
    from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import (
        GroupRows,
        NativeGDNWorkspace,
        NativePagedGDN,
        RequestTails,
    )

    def _state():
        running = torch.full((num_pages, 2, 2, 4), -3.0)
        entry = torch.full((num_pages, 2, 2, 4), -5.0)
        conv = torch.full((num_pages, 12, 3), 2.0, dtype=torch.bfloat16)
        group = GroupRows(capacity, num_pages, "cpu")
        tails = (
            torch.zeros(capacity + 1, 64, 1, 4, dtype=torch.bfloat16),
            torch.zeros(capacity + 1, 64, 2, 2, dtype=torch.bfloat16),
            torch.zeros(capacity + 1, 64, 2, dtype=torch.bfloat16),
            torch.zeros(capacity + 1, 64, 2, dtype=torch.bfloat16),
            torch.zeros(capacity + 1, dtype=torch.long),
        )
        return NativePagedGDN(
            capacity=capacity,
            conv_state=conv,
            ssm_state=running,
            entry_state=entry,
            group=group,
            tails=tails,
            conv_weight=torch.zeros(12, 4),
            conv_bias=None,
            A_log=torch.zeros(2),
            dt_bias=torch.zeros(2),
            num_k_heads=1,
            num_v_heads=2,
            head_k_dim=4,
            head_v_dim=2,
            device="cpu",
        )

    s0, s1 = _state(), _state()
    ws = NativeGDNWorkspace.__new__(NativeGDNWorkspace)
    ws._resync_rows = 32
    ws._resync_copy_plan = None
    ws.owner = RequestTails(capacity)
    ws.groups = {0: s0.group, 1: s1.group}
    ws.states = {"gdn0": s0, "gdn1": s1}
    ws.modules = {
        name: SimpleNamespace(
            A_log=st.A_log,
            dt_bias=st.dt_bias,
            tp_size=1,
            conv1d=SimpleNamespace(weight=st.conv_weight, bias=None),
        )
        for name, st in ws.states.items()
    }
    ws.step = {}
    ws._mamba_host_tables = {}

    class _FakeBlockTables:
        redirect_writes_to_null_block = False

        def __init__(self) -> None:
            self.block_tables = [
                SimpleNamespace(gpu=torch.zeros((capacity, max_blocks), dtype=torch.int32))
                for _ in range(2)
            ]
            self.num_blocks = SimpleNamespace(np=np.zeros((2, capacity), dtype=np.int32))

        def append_block_ids(self, req_index, new_block_ids, overwrite):
            for gid in range(2):
                start = 0 if overwrite else int(self.num_blocks.np[gid, req_index])
                ids = new_block_ids[gid]
                self.num_blocks.np[gid, req_index] = start + len(ids)

    bt = _FakeBlockTables()
    runner = SimpleNamespace(
        block_tables=bt,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    kv_cache_spec=SimpleNamespace(
                        mamba_cache_mode="align",
                        block_size=block_size,
                    )
                )
                for _ in range(2)
            ]
        ),
    )
    ws._bind_v2_block_tables(runner)
    return ws, runner, bt


def test_qwen35_v2_model_state_cls_and_sampler_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.sampling import Qwen35V2Sampler

    cls_lm = Qwen3_5MoeForCausalLM.get_model_state_cls()
    cls_cg = Qwen3_5MoeForConditionalGeneration.get_model_state_cls()
    assert cls_lm is cls_cg
    assert issubclass(cls_lm, MambaHybridModelState)

    state = object.__new__(cls_lm)
    fake_base = SimpleNamespace(
        use_flashinfer=True,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(np=np.ones(4, dtype=np.float32), gpu=None)
        ),
    )
    monkeypatch.setattr(native, "_sampler_enabled", True)
    custom = state.custom_sampler(fake_base)
    assert custom is not None
    wrapped, rejection = custom
    assert isinstance(wrapped, Qwen35V2Sampler)
    assert rejection is None
    assert fake_base.use_flashinfer is False

    monkeypatch.setattr(native, "_sampler_enabled", False)
    assert state.custom_sampler(fake_base) is None


def test_qwen35_v2_block_table_mirror_prepare_align_and_steady_decode_zero_ops() -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    ws, runner, bt = _make_v2_workspace(capacity=4, num_pages=16, block_size=128, max_blocks=8)

    # Request 0 at req_index=2 (cold 100-token prompt), Request 1 at req_index=0 (1-token cold prompt)
    bt.append_block_ids(2, ([5], [9]), overwrite=True)
    bt.append_block_ids(0, ([6], [10]), overwrite=True)
    assert ws._mamba_host_tables[0][2, 0] == 5
    assert ws._mamba_host_tables[1][2, 0] == 9
    assert ws._mamba_host_tables[0][0, 0] == 6
    assert ws._mamba_host_tables[1][0, 0] == 10

    # Step 1: 1-token cold prompt ("r1") + 100-token cold prompt ("r0") -> both classified as prefill in V2!
    ib1 = SimpleNamespace(
        num_reqs=2,
        req_ids=["r1", "r0"],
        idx_mapping_np=np.array([0, 2], dtype=np.intp),
        num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
        num_scheduled_tokens=np.array([1, 100], dtype=np.int32),
        is_prefilling_np=np.array([True, True], dtype=np.bool_),
    )
    ws.prepare_v2(runner, ib1)
    assert ws.groups[0].in_real_step is True
    assert ws.groups[0].prefill_host == ([6, 5], [0, 1, 101], [False, False])
    assert ws.groups[1].prefill_host == ([10, 9], [0, 1, 101], [False, False])
    # Cold rows zeroed in both groups.
    for page in (5, 6):
        assert torch.count_nonzero(ws.states["gdn0"].ssm_state[page]) == 0
        assert torch.count_nonzero(ws.states["gdn0"].entry_state[page]) == 0
        assert torch.count_nonzero(ws.states["gdn0"].conv_state[page]) == 0
    ws.finish()
    assert ws.groups[0].in_real_step is False
    assert ws.owner.positions == {"r1": 1, "r0": 100}

    # Step 2: Steady decode on both requests (no new blocks, no cold rows) -> ZERO tensor dispatches!
    ib2 = SimpleNamespace(
        num_reqs=2,
        req_ids=["r1", "r0"],
        idx_mapping_np=np.array([0, 2], dtype=np.intp),
        num_computed_tokens_np=np.array([1, 100], dtype=np.int32),
        num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
        is_prefilling_np=np.array([False, False], dtype=np.bool_),
    )

    class _NoTensorOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            raise AssertionError(f"steady V2 decode prepare_v2 dispatched {func}")

    with _NoTensorOps():
        ws.prepare_v2(runner, ib2)
    assert ws.groups[0].prefill_host == ([], [0], [])
    assert ws.groups[0].in_real_step is True
    ws.finish()
    assert ws.owner.positions == {"r1": 2, "r0": 101}

    # Step 3: Append block column 1 for r0 (align block boundary crossing 128 -> 129)
    ws.owner.positions["r0"] = 128
    bt.append_block_ids(2, ([11], [12]), overwrite=False)
    assert ws._mamba_host_tables[0][2, 1] == 11
    assert ws._mamba_host_tables[1][2, 1] == 12
    ws.states["gdn0"].entry_state[11].fill_(7.0)
    ib3 = SimpleNamespace(
        num_reqs=1,
        req_ids=["r0"],
        idx_mapping_np=np.array([2], dtype=np.intp),
        num_computed_tokens_np=np.array([128], dtype=np.int32),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        is_prefilling_np=np.array([False], dtype=np.bool_),
    )
    ws.prepare_v2(runner, ib3)
    row_r0 = ws.owner.rows["r0"]
    assert ws.groups[0].pages[row_r0] == 11
    assert ws.groups[1].pages[row_r0] == 12
    # Continuation crossing block boundary must NOT zero destination page!
    assert torch.all(ws.states["gdn0"].entry_state[11] == 7.0)
    ws.finish()
    ws.release("r0")
    ws.release("r1")
    assert not ws.owner.rows


def test_qwen35_v2_runner_hooks_lifecycle() -> None:
    events: list[str] = []

    class _FakeModelState:
        pass

    class _FakeRunnerV2:
        def __init__(self) -> None:
            self.compilation_config = SimpleNamespace(
                static_forward_context={"gdn": SimpleNamespace(_qwen35_native_pages=True)}
            )
            self.model_config = SimpleNamespace(enable_cumem_allocator=False)
            self.scheduler_config = SimpleNamespace(max_num_seqs=4)
            self.model_state = _FakeModelState()
            self.sampler = SimpleNamespace(clear=lambda: events.append("sampler_clear"))

        def profile_run(self):
            events.append("profile_run")
            return "ok"

        def profile_cudagraph_memory(self):
            events.append("profile_cg")
            return 0

        def initialize_kv_cache(self, *args, **kwargs):
            events.append("init_kv")
            return "inited"

        def execute_model(self, scheduler_output, *args, **kwargs):
            events.append("execute")
            ws = self._qwen35_gdn_workspace
            if not kwargs.get("dummy_run", False):
                ws.step["req0"] = (1, 0, 4)
            return None

        def shutdown(self):
            events.append("shutdown")
            return "down"

    class _FakeWorkspace:
        def __init__(self, runner) -> None:
            self.tails = {"gdn": (1,)}
            self.modules = {"gdn": object()}
            self.step = {}
            events.append("ws_init")

        def bind(self, runner) -> None:
            events.append("ws_bind")

        def unbind(self) -> None:
            events.append("ws_unbind")

        def release(self, rid: str) -> None:
            events.append(f"ws_release:{rid}")

        def finish(self) -> None:
            self.step.clear()
            events.append("ws_finish")

        def abort_step(self) -> None:
            self.step.clear()
            events.append("ws_abort")

    orig_ws = native.NativeGDNWorkspace
    try:
        native.NativeGDNWorkspace = _FakeWorkspace
        native._install_v2_runner_hooks(_FakeRunnerV2)
        # Idempotent re-install must not stack wrappers.
        native._install_v2_runner_hooks(_FakeRunnerV2)

        r = _FakeRunnerV2()
        r.profile_run()
        r.initialize_kv_cache(is_profiling=True)
        r.profile_cudagraph_memory()
        r.initialize_kv_cache(is_profiling=False)
        assert r.model_state._qwen35_workspace is r._qwen35_gdn_workspace
        assert r.model_state._qwen35_runner is r

        sched = SimpleNamespace(
            scheduled_cached_reqs=SimpleNamespace(resumed_req_ids={"resumed1"})
        )
        r.execute_model(sched)
        r.execute_model(sched, dummy_run=True)
        r.shutdown()
        assert not hasattr(r, "_qwen35_gdn_workspace")
    finally:
        native.NativeGDNWorkspace = orig_ws

    assert events == [
        "ws_init",
        "profile_run",
        "init_kv",
        "ws_bind",
        "profile_cg",
        "ws_unbind",
        "init_kv",
        "ws_bind",
        "ws_release:resumed1",
        "execute",
        "ws_finish",
        "execute",
        "sampler_clear",
        "shutdown",
        "ws_unbind",
    ]


def test_qwen35_v2_native_forward_core_dummy_and_missing_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing layer key in attn_metadata (V2 profile dummy run omits Mamba groups).
    ctx_missing = SimpleNamespace(attn_metadata={"other_attn": object()})
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(get_forward_context=lambda: ctx_missing),
    )
    layer = SimpleNamespace(prefix="gdn0", _qwen35_native_state=None)
    out = torch.zeros(4, 2, 2)
    native.native_forward_core(layer, torch.zeros(4, 12), torch.zeros(4, 2), torch.zeros(4, 2), out)
    assert torch.count_nonzero(out) == 0

    # 2. V2 PIECEWISE capture dummy prefill (in_real_step=False, np > 0) returns cleanly.
    md = SimpleNamespace(
        spec_sequence_masks=None,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=2,
        num_actual_tokens=8,
        non_spec_state_indices_tensor=torch.zeros(2, dtype=torch.int32),
        prefill_state_indices=torch.zeros(2, dtype=torch.int32),
        prefill_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False, False]),
    )
    ctx_dummy = SimpleNamespace(attn_metadata={"gdn0": md})
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(get_forward_context=lambda: ctx_dummy),
    )
    group = SimpleNamespace(in_real_step=False)
    state = SimpleNamespace(
        group=group,
        _prefill_native=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not prefill dummy")),
    )
    layer_dummy = SimpleNamespace(prefix="gdn0", _qwen35_native_state=state)
    out2 = torch.zeros(8, 2, 2)
    native.native_forward_core(
        layer_dummy, torch.zeros(8, 12), torch.zeros(8, 2), torch.zeros(8, 2), out2
    )
    assert torch.count_nonzero(out2) == 0


def test_invariant_veomni_arm_uses_default_v2_runner() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    arm_cfg = yaml.safe_load(
        (repo_root / "configs/rl/arms/invariant_veomni.yaml").read_text(encoding="utf-8")
    )
    env_vars = arm_cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    assert "VLLM_USE_V2_MODEL_RUNNER" not in env_vars


def test_shared_v2_gdn_runner_gate_and_wake_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    from types import ModuleType

    from invariant_kernel.integrations.vllm import gdn_v2_common as v2c

    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    v2c.assert_v2_model_runner(SimpleNamespace(use_v2_model_runner=True))

    with pytest.raises(RuntimeError, match="Model Runner V1"):
        v2c.assert_v2_model_runner(SimpleNamespace(use_v2_model_runner=False))

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    with pytest.raises(RuntimeError, match="Model Runner V1"):
        v2c.assert_v2_model_runner()
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)

    events: list[str] = []

    class _FakeWorker:
        def __init__(self, runner) -> None:
            self.model_runner = runner

        def wake_up(self, tags=None):
            events.append(f"wake:{tags}")
            return "ok"

    worker_mod = ModuleType("vllm.v1.worker.gpu_worker")
    worker_mod.Worker = _FakeWorker
    monkeypatch.setitem(sys.modules, worker_mod.__name__, worker_mod)

    assert v2c.register_v2_gdn_wake_reset() is True
    # Idempotent re-registration must not double-wrap and must keep (self, tags) signature for cs_sleep.
    wrapped = _FakeWorker.wake_up
    assert v2c.register_v2_gdn_wake_reset() is True
    assert _FakeWorker.wake_up is wrapped
    assert list(inspect.signature(_FakeWorker.wake_up).parameters) == ["self", "tags"]

    runner = SimpleNamespace(
        _qwen35_gdn_workspace=SimpleNamespace(reset=lambda: events.append("q35_reset")),
        model_state=SimpleNamespace(reset_gdn_state_on_wake=lambda: events.append("q38_reset")),
    )
    worker = _FakeWorker(runner)
    v2c.set_v2_gdn_host_step({"key": (0, 1, 8)})

    # Waking weights only leaves GDN caches untouched.
    worker.wake_up(tags=["weights"])
    assert events == ["wake:['weights']"]
    assert v2c.get_v2_gdn_host_step() is not None

    # Waking kv_cache or all (tags=None) clears host step and resets both Q35 & Q38.
    worker.wake_up(tags=["kv_cache"])
    assert events == ["wake:['weights']", "wake:['kv_cache']", "q35_reset", "q38_reset"]
    assert v2c.get_v2_gdn_host_step() is None

    v2c.set_v2_gdn_host_step({"key": (0, 1, 8)})
    worker.wake_up(tags=None)
    assert events[-3:] == ["wake:None", "q35_reset", "q38_reset"]
    assert v2c.get_v2_gdn_host_step() is None

    # Simulating cs_sleep replacing GPUWorker.wake_up without @wraps must not double-wrap.
    _FakeWorker.wake_up = lambda self, tags=None: events.append(f"cs_wake:{tags}")
    assert v2c.register_v2_gdn_wake_reset() is True
    worker.wake_up(["kv_cache"])
    assert events[-1] == "cs_wake:['kv_cache']"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("num_logprobs", [0, 1])
def test_qwen35_v2_sampler_zero_ulp_vs_training(
    temperature: float,
    num_logprobs: int,
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Qwen3.5 V2 sampler GPU test requires SM100/B200")
    pytest.importorskip("vllm")

    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    from invariant_kernel.integrations.transformers._chunked_output_base import (
        rollout_tempered_logits_fp32,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.sampling import wrap_v2_sampler
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs

    device = torch.device("cuda")
    batch = 96
    vocab = 248320

    req_states = RequestState(
        max_num_reqs=batch,
        max_model_len=64,
        max_num_batched_tokens=batch,
        num_speculative_steps=0,
        vocab_size=vocab,
        device=device,
    )
    vllm_config = SimpleNamespace(reasoning_config=None)
    base_sampler = Sampler(
        vllm_config=vllm_config,
        max_num_reqs=batch,
        vocab_size=vocab,
        device=device,
        req_states=req_states,
        logprobs_mode="processed_logprobs",
    )
    sampler = wrap_v2_sampler(base_sampler)

    sp = SamplingParams(
        temperature=temperature,
        top_p=1.0,
        top_k=-1,
        seed=1234,
        logprobs=num_logprobs,
    )
    for i in range(batch):
        req_states.add_request(
            req_id=f"req_{i}",
            prompt_len=4,
            all_token_ids=[1, 2, 3, 4],
            num_computed_tokens=4,
            max_tokens=16,
        )
        req_idx = req_states.req_id_to_index[f"req_{i}"]
        sampler.add_request(req_idx, sp)
    req_states.apply_staged_writes()
    sampler.apply_staged_writes()

    buffers = InputBuffers(max_num_reqs=batch, max_num_tokens=batch, device=device)
    input_batch = InputBatch.make_dummy(batch, batch, buffers)
    input_batch.seq_lens.fill_(5)

    torch.manual_seed(2026)
    logits = torch.randn((batch, vocab), device=device, dtype=torch.bfloat16)
    logits[:, 248077:] = -float("inf")

    with torch.inference_mode():
        out = sampler(logits, input_batch)
        sampled_ids = out.sampled_token_ids.view(-1)
        vllm_selected_lp = out.logprobs_tensors.logprobs[:, 0]

        temps = torch.full((batch,), temperature, device=device, dtype=torch.float32)
        train_tempered = rollout_tempered_logits_fp32(logits, temps)
        train_selected_lp = qwen35_selected_logprobs(train_tempered, sampled_ids)

        torch.cuda.synchronize()
        diff_bits = int(
            (vllm_selected_lp.view(torch.int32) != train_selected_lp.view(torch.int32))
            .sum()
            .item()
        )
        assert diff_bits == 0, (
            f"V2 sampler vs training selected logprob mismatch ({diff_bits}/{batch} rows) "
            f"for temp={temperature}, num_logprobs={num_logprobs}"
        )
    sampler.clear()
