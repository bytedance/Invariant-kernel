# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for Wave 4B Qwen3.8 RL rollout optimizations and precompile gaps."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from fnmatch import filter as fnmatch_filter
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from types import ModuleType, SimpleNamespace

import pytest
import torch
import yaml

from invariant_kernel.integrations.verl.qwen3_8 import worker as q38_worker

_TOOLS_DIR = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import precompile_kernels as pk  # noqa: E402


_REALISTIC_QWEN38_PARAM_NAMES = (
    # Frozen multimodal visual tower (including merger)
    "visual.patch_embed.proj.weight",
    "visual.patch_embed.proj.bias",
    "visual.pos_embed.weight",
    "visual.blocks.0.attn.qkv.weight",
    "visual.blocks.0.attn.proj.weight",
    "visual.blocks.0.mlp.linear_fc1.weight",
    "visual.blocks.0.mlp.linear_fc2.weight",
    "visual.merger.norm.weight",
    "visual.merger.linear_fc1.weight",
    "visual.merger.linear_fc2.weight",
    # Frozen GPU-resident PLE dense weights (~65.7 MB)
    "language_model.model.layers.1.ple.kv_proj.weight",
    "language_model.model.layers.1.ple.norm_key.weight",
    "language_model.model.layers.1.ple.norm_query.weight",
    "language_model.model.layers.1.ple.norm_conv.weight",
    "language_model.model.layers.1.ple.conv1d.weight",
    # Frozen UVA-offloaded PLE ngram table (25.6 GB/rank in pinned host RAM)
    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight",
    # Trainable language weights (exported by VeOmni/FSDP update_weights)
    "language_model.model.embed_tokens.weight",
    "language_model.lm_head.weight",
    "language_model.model.norm.weight",
    "language_model.model.layers.0.linear_attn.in_proj_qkvz.weight",
    "language_model.model.layers.0.linear_attn.out_proj.weight",
    "language_model.model.layers.0.mlp.experts.w13_weight",
    "language_model.model.layers.0.mlp.experts.w2_weight",
    "language_model.model.layers.0.mlp.shared_expert.gate_up_proj.weight",
    "language_model.model.layers.0.hyper_connection_mixer.input_mix_weight_down_block_inject.weight",
    "language_model.model.layers.3.self_attn.qkv_proj.weight",
    "language_model.model.layers.3.self_attn.o_proj.weight",
)


def _match_vllm_sleep_patterns(
    param_names: tuple[str, ...], patterns: list[str]
) -> set[str]:
    """Mirror ``vllm.v1.worker.gpu_worker.Worker._save_sleep_parameters`` fnmatch check."""
    matched: set[str] = set()
    for pattern in patterns:
        hits = fnmatch_filter(param_names, pattern)
        if not hits and pattern != "draft.*":
            raise ValueError(f"No parameter matches sleep retention: {pattern}")
        matched.update(hits)
    return matched


def test_setup_worker_remains_stdlib_only_after_wave4b_opts() -> None:
    code = """
import sys
from invariant_kernel.integrations.verl.qwen3_8.worker import setup_worker
setup_worker(); setup_worker()
assert not {'torch', 'vllm', 'verl', 'transformers', 'ray'}.intersection(sys.modules)
"""
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_sleep_preserve_patterns_uva_offload_and_fnmatch_exact_parity() -> None:
    hf_cfg = SimpleNamespace(
        model_type="qwen4_exp",
        language_model_only=False,
        text_config=SimpleNamespace(ple_layer_ids=[2]),
    )
    frozen_gpu = {
        n
        for n in _REALISTIC_QWEN38_PARAM_NAMES
        if (n.startswith("visual.") or ".ple." in n) and "ngram_embedding" not in n
    }
    ngram_param = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    trainable = {
        n for n in _REALISTIC_QWEN38_PARAM_NAMES if not n.startswith("visual.") and ".ple." not in n
    }

    # Standard qwen38.yaml: UVA-offloaded ngram_embedding excluded from sleep copy.
    uva_kwargs = {"cpu_offload_gb": 32, "cpu_offload_params": ["ngram_embedding"]}
    patterns_uva = q38_worker._qwen38_sleep_preserve_parameter_names(hf_cfg, uva_kwargs)
    assert patterns_uva == [
        "visual.*",
        "*.ple.kv_proj.*",
        "*.ple.norm_*",
        "*.ple.conv1d.*",
    ]
    matched_uva = _match_vllm_sleep_patterns(_REALISTIC_QWEN38_PARAM_NAMES, patterns_uva)
    assert matched_uva == frozen_gpu
    assert ngram_param not in matched_uva
    assert matched_uva.isdisjoint(trainable)

    # engram_config cpu_offload (both dict and JSON string forms) also skips ngram copy.
    for engram_val in ({"cpu_offload": True}, json.dumps({"cpu_offload": True})):
        assert (
            q38_worker._qwen38_sleep_preserve_parameter_names(
                hf_cfg, {"engram_config": engram_val}
            )
            == patterns_uva
        )

    # GPU-resident ngram_embedding (no offload or unrelated cpu_offload_params): keep all *.ple.*.
    for gpu_kwargs in (
        {},
        {"cpu_offload_gb": 0, "cpu_offload_params": ["ngram_embedding"]},
        {"cpu_offload_gb": 32, "cpu_offload_params": ["experts"]},
        {"cpu_offload_gb": 32},
    ):
        patterns_gpu = q38_worker._qwen38_sleep_preserve_parameter_names(hf_cfg, gpu_kwargs)
        assert patterns_gpu == ["visual.*", "*.ple.*"]
        matched_gpu = _match_vllm_sleep_patterns(_REALISTIC_QWEN38_PARAM_NAMES, patterns_gpu)
        assert matched_gpu == (frozen_gpu | {ngram_param})
        assert matched_gpu.isdisjoint(trainable)

    # language_model_only omits visual.* (via engine_kwargs, multimodal_config, or hf_config).
    assert q38_worker._qwen38_sleep_preserve_parameter_names(
        hf_cfg, {"language_model_only": True, **uva_kwargs}
    ) == ["*.ple.kv_proj.*", "*.ple.norm_*", "*.ple.conv1d.*"]
    assert q38_worker._qwen38_sleep_preserve_parameter_names(
        hf_cfg, {"multimodal_config": {"language_model_only": True}, **uva_kwargs}
    ) == ["*.ple.kv_proj.*", "*.ple.norm_*", "*.ple.conv1d.*"]

    # Empty ple_layer_ids omits PLE patterns; combined with language_model_only returns [].
    no_ple_cfg = SimpleNamespace(
        model_type="qwen4_exp",
        language_model_only=True,
        text_config=SimpleNamespace(ple_layer_ids=[]),
    )
    assert q38_worker._qwen38_sleep_preserve_parameter_names(no_ple_cfg, uva_kwargs) == []


def test_sleep_hybrid_uses_level2_when_preserved_and_fails_closed_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.build_cli_args_from_config = lambda cfg: []

    class _FakeEngine:
        def __init__(self) -> None:
            self.sleep_levels: list[int] = []
            self.encoder_resets: int = 0

        async def sleep(self, level: int = 1) -> None:
            self.sleep_levels.append(level)

        async def reset_encoder_cache(self) -> None:
            self.encoder_resets += 1

    class _FakeHttpServer:
        def __init__(self, model_type: str, resolved_level: int = 2) -> None:
            self.model_config = SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type=model_type,
                    language_model_only=False,
                    text_config=SimpleNamespace(ple_layer_ids=[2]),
                )
            )
            self.engine = _FakeEngine()
            self._resolved_level = resolved_level
            self.orig_sleep_calls = 0

        def _preprocess_engine_kwargs(self, engine_kwargs: dict) -> None:
            engine_kwargs.setdefault("orig_preprocess", True)

        def _resolve_sleep_level(self) -> int:
            return self._resolved_level

        async def release_kv_cache(self) -> None:
            await self.engine.sleep(level=self._resolve_sleep_level())

        async def _sleep_hybrid(self) -> None:
            self.orig_sleep_calls += 1
            await self.engine.sleep(level=self._resolve_sleep_level())
            await self.engine.reset_encoder_cache()

    fake_mod.vLLMHttpServer = _FakeHttpServer
    q38_worker._patch(fake_mod)
    # Idempotence check: re-patching must not double-wrap.
    q38_worker._patch(fake_mod)

    # 1) vLLM supports sleep_preserve_parameter_names -> injects patterns and delegates to level 2.
    monkeypatch.setattr(q38_worker, "_vllm_supports_sleep_preserve_parameter_names", lambda: True)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    srv = _FakeHttpServer("qwen4_exp", resolved_level=2)
    ek = {
        "cpu_offload_gb": 32,
        "cpu_offload_params": ["ngram_embedding"],
        "sleep_preserve_parameter_names": ["custom.keep.*", "visual.*"],
    }
    srv._preprocess_engine_kwargs(ek)
    assert ek["orig_preprocess"] is True
    assert ek["sleep_preserve_parameter_names"] == [
        "custom.keep.*",
        "visual.*",
        "*.ple.kv_proj.*",
        "*.ple.norm_*",
        "*.ple.conv1d.*",
    ]
    assert srv._q38_sleep_level2_preserved is True
    asyncio.run(srv._sleep_hybrid())
    assert srv.orig_sleep_calls == 1
    assert srv.engine.sleep_levels == [2]
    assert srv.engine.encoder_resets == 1

    # 2) LoRA/MTP case (_resolve_sleep_level() -> 1) still respected via delegation.
    srv_lora = _FakeHttpServer("qwen4_exp", resolved_level=1)
    srv_lora._preprocess_engine_kwargs({"cpu_offload_gb": 32, "cpu_offload_params": ["ngram_embedding"]})
    asyncio.run(srv_lora._sleep_hybrid())
    assert srv_lora.orig_sleep_calls == 1
    assert srv_lora.engine.sleep_levels == [1]

    # 3) Fail-closed if _preprocess_engine_kwargs was never invoked (both _sleep_hybrid & _resolve_sleep_level).
    srv_unprepped = _FakeHttpServer("qwen4_exp", resolved_level=2)
    assert srv_unprepped._resolve_sleep_level() == 1
    asyncio.run(srv_unprepped.release_kv_cache())
    asyncio.run(srv_unprepped._sleep_hybrid())
    assert srv_unprepped.orig_sleep_calls == 0
    assert srv_unprepped.engine.sleep_levels == [1, 1]
    assert srv_unprepped.engine.encoder_resets == 1

    # 4) Fail-closed if vLLM ModelConfig lacks sleep_preserve_parameter_names (incl. release_kv_cache()).
    monkeypatch.setattr(q38_worker, "_vllm_supports_sleep_preserve_parameter_names", lambda: False)
    srv_old_vllm = _FakeHttpServer("qwen4_exp", resolved_level=2)
    ek_old: dict = {"cpu_offload_gb": 32, "cpu_offload_params": ["ngram_embedding"]}
    srv_old_vllm._preprocess_engine_kwargs(ek_old)
    assert "sleep_preserve_parameter_names" not in ek_old
    assert srv_old_vllm._q38_sleep_level2_preserved is False
    assert srv_old_vllm._resolve_sleep_level() == 1
    asyncio.run(srv_old_vllm.release_kv_cache())
    asyncio.run(srv_old_vllm._sleep_hybrid())
    assert srv_old_vllm.orig_sleep_calls == 0
    assert srv_old_vllm.engine.sleep_levels == [1, 1]
    assert srv_old_vllm.engine.encoder_resets == 1

    # 5) Non-qwen4_exp leaves kwargs untouched and delegates directly.
    monkeypatch.setattr(q38_worker, "_vllm_supports_sleep_preserve_parameter_names", lambda: True)
    srv_other = _FakeHttpServer("qwen3_5", resolved_level=2)
    ek_other: dict = {}
    srv_other._preprocess_engine_kwargs(ek_other)
    assert "sleep_preserve_parameter_names" not in ek_other
    assert srv_other._resolve_sleep_level() == 2
    asyncio.run(srv_other._sleep_hybrid())
    assert srv_other.orig_sleep_calls == 1
    assert srv_other.engine.sleep_levels == [2]


def test_sleep_preserve_cli_roundtrip_with_verl_and_vllm() -> None:
    pytest.importorskip("verl")
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm_rollout import utils as verl_vllm_utils
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    assert q38_worker._vllm_supports_sleep_preserve_parameter_names() is True

    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.build_cli_args_from_config = verl_vllm_utils.build_cli_args_from_config

    class _DummyServer:
        async def _sleep_hybrid(self) -> None:
            return None

    fake_mod.vLLMHttpServer = _DummyServer
    q38_worker._patch(fake_mod)

    patterns = ["visual.*", "*.ple.kv_proj.*", "*.ple.norm_*", "*.ple.conv1d.*"]
    cli_args = fake_mod.build_cli_args_from_config(
        {
            "enable_chunked_prefill": False,
            "enable_prefix_caching": True,
            "cpu_offload_gb": 32,
            "cpu_offload_params": ["ngram_embedding"],
            "sleep_preserve_parameter_names": patterns,
        }
    )
    parser = FlexibleArgumentParser()
    AsyncEngineArgs.add_cli_args(parser)
    parsed = parser.parse_args(cli_args)
    assert parsed.sleep_preserve_parameter_names == patterns
    assert parsed.enable_chunked_prefill is False
    assert parsed.enable_prefix_caching is True
    assert parsed.cpu_offload_gb == 32.0
    assert parsed.cpu_offload_params == ["ngram_embedding"]


def test_generate_defaults_output_kind_to_final_only() -> None:
    pytest.importorskip("vllm")
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.build_cli_args_from_config = lambda cfg: []

    class _FakeHttpServer:
        def __init__(self, model_type: str) -> None:
            self.model_config = SimpleNamespace(
                hf_config=SimpleNamespace(model_type=model_type)
            )
            self.seen_sampling_params: list[dict] = []

        async def _sleep_hybrid(self) -> None:
            return None

        async def generate(
            self,
            prompt_ids: list[int],
            sampling_params: dict,
            request_id: str,
            priority: int = 0,
        ) -> dict:
            del prompt_ids, request_id, priority
            self.seen_sampling_params.append(dict(sampling_params))
            return sampling_params

    orig_sig = inspect.signature(_FakeHttpServer.generate)
    fake_mod.vLLMHttpServer = _FakeHttpServer
    q38_worker._patch(fake_mod)
    q38_worker._patch(fake_mod)
    assert inspect.signature(_FakeHttpServer.generate) == orig_sig

    srv_q38 = _FakeHttpServer("qwen4_exp")

    # Keyword argument path: injects FINAL_ONLY without mutating caller dict.
    caller_kw = {"temperature": 1.0, "top_p": 1.0, "logprobs": 0}
    out_kw = asyncio.run(
        srv_q38.generate(prompt_ids=[1, 2], sampling_params=caller_kw, request_id="r1")
    )
    assert "output_kind" not in caller_kw
    assert out_kw["output_kind"] == RequestOutputKind.FINAL_ONLY
    sp_obj = SamplingParams(max_tokens=16, **out_kw)
    assert sp_obj.output_kind == RequestOutputKind.FINAL_ONLY
    assert sp_obj.logprobs == 0

    # Positional argument path: injects FINAL_ONLY without mutating caller dict.
    caller_pos = {"temperature": 0.6}
    out_pos = asyncio.run(srv_q38.generate([1, 2], caller_pos, "r2"))
    assert "output_kind" not in caller_pos
    assert out_pos["output_kind"] == RequestOutputKind.FINAL_ONLY

    # Explicit override is respected verbatim.
    caller_override = {"temperature": 1.0, "output_kind": RequestOutputKind.CUMULATIVE}
    out_override = asyncio.run(
        srv_q38.generate(prompt_ids=[1, 2], sampling_params=caller_override, request_id="r3")
    )
    assert out_override["output_kind"] == RequestOutputKind.CUMULATIVE

    # Non-qwen4_exp server leaves sampling_params untouched.
    srv_other = _FakeHttpServer("qwen3_5")
    caller_other = {"temperature": 1.0}
    out_other = asyncio.run(
        srv_other.generate(prompt_ids=[1, 2], sampling_params=caller_other, request_id="r4")
    )
    assert "output_kind" not in out_other


def test_final_only_abort_all_requests_does_not_stall_admitting() -> None:
    pytest.importorskip("vllm")

    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.build_cli_args_from_config = lambda cfg: []

    class _AbortTestServer:
        def __init__(self, *, exit_during_abort: bool) -> None:
            self.model_config = SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen4_exp")
            )
            self.node_rank = 0
            self._admitting = 0
            self._submission_paused = False
            self._rejecting = False
            self._resume_event = asyncio.Event()
            self._resume_event.set()
            self._exit_during_abort = exit_during_abort
            self._finish_events: dict[str, asyncio.Event] = {}
            self.engine = SimpleNamespace(
                output_processor=SimpleNamespace(
                    request_states={},
                    external_req_ids=defaultdict(list),
                )
            )

        async def _park_until_admitted(self, request_id: str):
            del request_id
            while self._submission_paused:
                if self._rejecting:
                    return "rejected"
                await self._resume_event.wait()
            self._admitting += 1
            return None

        async def generate(self, prompt_ids, sampling_params, request_id: str):
            del prompt_ids, sampling_params
            rejected = await self._park_until_admitted(request_id)
            if rejected is not None:
                return rejected
            ev = asyncio.Event()
            self._finish_events[request_id] = ev
            admitted = False
            internal_id = f"{request_id}-deadbeef"
            try:
                # Mirror vLLM 0.32 InputProcessor randomization + OutputProcessor indexing.
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.engine.output_processor.request_states[internal_id] = object()
                self.engine.output_processor.external_req_ids[request_id].append(internal_id)
                await ev.wait()
                # FINAL_ONLY emits one final RequestOutput (or empty aborted output).
                admitted = True
                self._admitting -= 1
                return "done"
            finally:
                self.engine.output_processor.request_states.pop(internal_id, None)
                self.engine.output_processor.external_req_ids.pop(request_id, None)
                if not admitted:
                    self._admitting -= 1

        async def abort_all_requests(
            self, reset_prefix_cache: bool = True, reject_request: bool = False
        ):
            del reset_prefix_cache
            self._submission_paused = True
            self._rejecting = reject_request
            self._resume_event.clear()
            # Upstream barrier stalls if FINAL_ONLY kept self._admitting > 0.
            assert self._admitting == 0, f"barrier stalled with _admitting={self._admitting}"
            request_ids = list(self.engine.output_processor.request_states.keys())
            if self._exit_during_abort:
                for ev in list(self._finish_events.values()):
                    ev.set()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            return {"aborted": request_ids}

    fake_mod.vLLMHttpServer = _AbortTestServer
    q38_worker._patch(fake_mod)
    q38_worker._patch(fake_mod)

    async def _run_scenarios() -> None:
        # Scenario A: in-flight FINAL_ONLY request with randomized internal ID aborts during
        # orig_abort, while abort_all_requests starts right before OutputProcessor.add_request runs.
        srv_a = _AbortTestServer(exit_during_abort=True)
        task_a = asyncio.create_task(
            srv_a.generate(prompt_ids=[1], sampling_params={"temperature": 1.0}, request_id="req_a")
        )
        while "req_a" not in getattr(srv_a, "_q38_final_only_admitted_ids", ()):
            await asyncio.sleep(0)
        assert srv_a._admitting == 1
        # Start abort before req_a lands in external_req_ids so polling exercises non-mutating .get().
        res_abort_a = await asyncio.wait_for(
            srv_a.abort_all_requests(reject_request=True), timeout=1.0
        )
        assert res_abort_a == {"aborted": ["req_a-deadbeef"]}
        # Parked request after gate closed is rejected without stalling or altering _admitting.
        rejected_out = await asyncio.wait_for(
            srv_a.generate(prompt_ids=[2], sampling_params={"temperature": 1.0}, request_id="req_parked"),
            timeout=1.0,
        )
        assert rejected_out == "rejected"
        assert await asyncio.wait_for(task_a, timeout=1.0) == "done"
        assert srv_a._admitting == 0
        assert dict(srv_a.engine.output_processor.external_req_ids) == {}

        # Scenario B: in-flight FINAL_ONLY request finishes after orig_abort returns.
        srv_b = _AbortTestServer(exit_during_abort=False)
        task_b = asyncio.create_task(
            srv_b.generate(prompt_ids=[1], sampling_params={"temperature": 1.0}, request_id="req_b")
        )
        while "req_b-deadbeef" not in srv_b.engine.output_processor.request_states:
            await asyncio.sleep(0)
        await asyncio.wait_for(srv_b.abort_all_requests(), timeout=1.0)
        # While still in-flight post-abort, _admitting remains 1 until generate finishes.
        assert srv_b._admitting == 1
        srv_b._finish_events["req_b"].set()
        assert await asyncio.wait_for(task_b, timeout=1.0) == "done"
        assert srv_b._admitting == 0
        assert dict(srv_b.engine.output_processor.external_req_ids) == {}

    asyncio.run(_run_scenarios())


def test_final_only_abort_all_requests_abort_only_preserves_admission_state() -> None:
    """VeRL 0.10.0 abort_all_requests(..., abort_only=True) must not pause admission or clear _resume_event."""
    fake_mod = ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    fake_mod.build_cli_args_from_config = lambda cfg: []

    class _AbortOnlyServer:
        def __init__(self) -> None:
            self.node_rank = 0
            self.model_config = SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen4_exp")
            )
            self._submission_paused = False
            self._rejecting = False
            self._resume_event = asyncio.Event()
            self._resume_event.set()
            self._admitting = 1
            self._q38_final_only_admitted_ids = {"req_inflight"}
            self.calls: list[tuple[tuple, dict]] = []

        async def generate(self, *args, **kwargs):
            return (args, kwargs)

        async def _park_until_admitted(self, *args, **kwargs):
            return None

        async def abort_all_requests(
            self,
            reset_prefix_cache: bool = True,
            reject_request: bool = False,
            abort_only: bool = False,
        ):
            self.calls.append(((reset_prefix_cache, reject_request, abort_only), {}))
            if abort_only:
                return {"aborted_count": 1, "request_ids": ["req_inflight"]}
            self._submission_paused = True
            self._rejecting = reject_request
            self._resume_event.clear()
            return {"aborted_count": 1, "request_ids": ["req_inflight"]}

    fake_mod.vLLMHttpServer = _AbortOnlyServer
    q38_worker._patch(fake_mod)

    async def _run() -> None:
        # Keyword form: abort_only=True must bypass pause/reject mutation.
        srv_kw = _AbortOnlyServer()
        out_kw = await srv_kw.abort_all_requests(
            reset_prefix_cache=True, reject_request=True, abort_only=True
        )
        assert out_kw == {"aborted_count": 1, "request_ids": ["req_inflight"]}
        assert srv_kw._submission_paused is False
        assert srv_kw._rejecting is False
        assert srv_kw._resume_event.is_set() is True
        assert srv_kw.calls == [((True, True, True), {})]

        # Positional form: args[2] == True must also bypass pause/reject mutation.
        srv_pos = _AbortOnlyServer()
        out_pos = await srv_pos.abort_all_requests(False, True, True)
        assert out_pos == {"aborted_count": 1, "request_ids": ["req_inflight"]}
        assert srv_pos._submission_paused is False
        assert srv_pos._rejecting is False
        assert srv_pos._resume_event.is_set() is True
        assert srv_pos.calls == [((False, True, True), {})]

    asyncio.run(_run())


def test_qwen38_yaml_max_num_seqs_128_and_fp8_arm_isolation() -> None:
    from entry.rl.main import compose_recipe
    from entry.rl.validate import validate_arm_isolation

    repo_root = Path(__file__).resolve().parents[2]
    model_cfg = yaml.safe_load(
        (repo_root / "configs/rl/models/qwen38.yaml").read_text(encoding="utf-8")
    )
    rollout = model_cfg["actor_rollout_ref"]["rollout"]
    assert rollout["max_num_seqs"] == 128
    assert rollout["max_num_batched_tokens"] >= rollout["max_num_seqs"]

    fp8 = compose_recipe("qwen38_geo3k_8gpu_fp8", arm="invariant_veomni_fp8")
    bf16 = compose_recipe("qwen38_geo3k_8gpu_fp8", arm="invariant_veomni")
    assert fp8.config["actor_rollout_ref"]["rollout"]["max_num_seqs"] == 128
    assert bf16.config["actor_rollout_ref"]["rollout"]["max_num_seqs"] == 128
    iso = validate_arm_isolation(
        fp8.config,
        bf16.config,
        arm_a="invariant_veomni_fp8",
        arm_b="invariant_veomni",
    )
    assert iso["ok"], f"arm isolation failed: {iso['violations']}"


def _empty_bf16(
    device: object,
    shape: tuple[int, ...],
    scale: float = 1.0,
    requires_grad: bool = False,
) -> torch.Tensor:
    del scale
    return torch.empty(shape, dtype=torch.bfloat16, device=device, requires_grad=requires_grad)


def test_precompile_qwen38_gr_all_buckets_and_virtual_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gr_calls: list[tuple[int, int, int]] = []
    compile_calls: list[tuple[int, bool, dict]] = []

    fake_fused_ops = types.ModuleType("invariant_kernel.kernels.qwen38.gr.fused_ops")
    fake_fused_ops._get_inj_bwd_runner = lambda: None
    fake_fused_ops._get_rms_bwd_runner = lambda has_res, has_inj: None
    fake_fused_ops.gr_inject_combine_fwd = lambda *args: None
    fake_fused_ops.gr_inject_combine_norm_fwd = lambda *args, **kwargs: None

    fake_up_gate = types.ModuleType("invariant_kernel.kernels.qwen38.gr.fused_up_gate")
    fake_up_gate._get_up_gate_runner = lambda nt, *, store_gate: None

    fake_gr_mod = types.ModuleType("invariant_kernel.kernels.qwen38.gr.gated_residual")
    fake_gr_mod._ensure_gr_up_spec_registered = lambda spec_key, device: None
    fake_gr_mod._gr_up_extra_specs = lambda: {}

    fake_virtual = types.ModuleType("invariant_kernel.kernels.qwen38.gr.virtual")
    fake_virtual.gr_gemm = lambda x, w, out: gr_calls.append(
        (int(x.shape[0]), int(w.shape[0]), int(x.shape[1]))
    )
    fake_virtual._selected_virtual_config = lambda m, n: {
        "tile_m": 256,
        "tile_n": 160,
        "tile_k": 64,
        "cluster_m": 2,
        "cluster_n": 1,
        "persistent": True,
        "use_clc": True,
        "acc_stages": None,
        "epi_stages": 2,
        "raster_order": "AlongM",
        "swizzle": 1,
    }
    fake_virtual._compile = lambda *, n, debug, **cfg: compile_calls.append((n, debug, cfg))

    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    for mod in (fake_fused_ops, fake_up_gate, fake_gr_mod, fake_virtual):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    res = pk._precompile_qwen38_gr(torch.device("cpu"), forward_only=False)
    for n in (320, 336):
        for m in (4, 64, 128, 256, 384, 512, 1024, 4096, 8192):
            assert (m, n, 10240) in gr_calls
    for m in (4, 64, 128, 512, 2048):
        assert (m, 4, 10240) in gr_calls
    assert res["virtual_extra"] == [[32768, 320, 10240]]
    assert len(compile_calls) == 1 and compile_calls[0][0] == 320 and compile_calls[0][1] is False

    compile_calls.clear()
    res_fwd = pk._precompile_qwen38_gr(torch.device("cpu"), forward_only=True)
    assert res_fwd["virtual_extra"] == []
    assert compile_calls == []


def test_precompile_qwen38_vision_and_dry_run_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "vision" in pk.QWEN38_SUITES
    calls: list[tuple[int, int, int, bool]] = []

    def _fake_linear_bi(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        calls.append((int(x.shape[0]), int(w.shape[0]), int(w.shape[1]), b is not None))
        return torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)

    fake_vllm_bi = types.ModuleType("vllm.model_executor.determinism.batch_invariant")
    fake_vllm_bi.linear_batch_invariant = _fake_linear_bi
    monkeypatch.setitem(sys.modules, fake_vllm_bi.__name__, fake_vllm_bi)
    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)

    res = pk._precompile_qwen38_vision(torch.device("cpu"), forward_only=True)
    assert res["m_buckets"] == [64, 68]
    # Both 16-aligned and non-16-aligned TP4 ViT MLP shapes (1076 % 16 == 4) covered with/without bias.
    for m in (64, 68):
        for has_bias in (False, True):
            assert (m, 1076, 1152, has_bias) in calls
            assert (m, 1152, 1076, has_bias) in calls
            assert (m, 4304, 1152, has_bias) in calls
            assert (m, 2560, 4608, has_bias) in calls
            assert (m, 1152, 1536, has_bias) in calls

    rc = pk.main(
        [
            "--model",
            "qwen38",
            "--aot-dir",
            str(tmp_path / "aot"),
            "--cache-root",
            str(tmp_path / "cache"),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "qwen38.vision" in payload["suites"]


def test_precompile_qwen38_logprob_warms_vllm_topk_and_skips_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topk_calls: list[tuple[tuple[int, int], torch.dtype, tuple[int, int], torch.dtype]] = []

    def _fake_compute_token_logprobs(
        logits: torch.Tensor, token_ids: torch.Tensor
    ) -> torch.Tensor:
        topk_calls.append(
            (tuple(logits.shape), logits.dtype, tuple(token_ids.shape), token_ids.dtype)
        )
        return torch.empty(token_ids.shape, dtype=torch.float32, device=logits.device)

    fake_vllm_lp = types.ModuleType("vllm.v1.worker.gpu.sample.logprob")
    fake_vllm_lp.compute_token_logprobs = _fake_compute_token_logprobs

    fake_lin = types.ModuleType("invariant_kernel.kernels.qwen38.linear_sm100")
    fake_lin.QWEN38_HEAD_VOCAB_SIZE = 248320

    fake_ls = types.ModuleType("invariant_kernel.kernels.qwen38.log_softmax")
    fake_ls.qwen38_selected_logprobs = lambda logits, ids: torch.empty(ids.shape)

    fake_sb = types.ModuleType("invariant_kernel.kernels.common.logprob.selected_backward")
    fake_sb.selected_logprob_first_order_vjp = lambda *args: None

    fake_sfb = types.ModuleType("invariant_kernel.kernels.common.logprob.softmax_backward")
    fake_sfb.selected_logprob_logits_vjp = lambda *args: None
    fake_sfb.selected_logprob_logits_vjp_fast = lambda *args: None

    monkeypatch.setattr(
        pk,
        "_warm_selected_logprob_suite",
        lambda device, vocab_size, *args, **kwargs: {
            "vocab_size": vocab_size,
            "forward_only": kwargs["forward_only"],
        },
    )
    for mod in (fake_vllm_lp, fake_lin, fake_ls, fake_sb, fake_sfb):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    res = pk._precompile_qwen38_logprob(torch.device("cpu"), forward_only=True)
    assert res["optional_components"]["vllm_topk_log_softmax"] == {
        "vocab_size": 248320,
        "dtypes": ["bfloat16", "float32"],
        "num_logprobs": 1,
    }
    assert topk_calls == [
        ((4, 248320), torch.bfloat16, (4, 1), torch.int64),
        ((4, 248320), torch.float32, (4, 1), torch.int64),
    ]

    # Graceful skip when vLLM logprob kernel raises or is unavailable.
    def _boom(*args, **kwargs):
        raise RuntimeError("no cuda")

    fake_vllm_lp.compute_token_logprobs = _boom
    res_skip = pk._precompile_qwen38_logprob(torch.device("cpu"), forward_only=True)
    assert str(res_skip["optional_components"]["vllm_topk_log_softmax"]).startswith(
        "skipped: RuntimeError"
    )


def test_precompile_qwen38_gdn_warms_ple_prefix_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ple_calls: list[tuple[tuple[int, ...], tuple[int, ...], bool, int]] = []

    def _fake_ple_write(
        x_p: torch.Tensor,
        conv_state: torch.Tensor,
        pages: torch.Tensor,
        starts,
        ends,
        offsets,
        width: int,
        *,
        previous: torch.Tensor | None = None,
    ) -> None:
        del x_p, pages, starts, ends, offsets
        ple_calls.append(
            (tuple(conv_state.shape), tuple(conv_state.stride()), previous is not None, int(width))
        )

    fake_ple = types.ModuleType("invariant_kernel.kernels.qwen38.ple_prefix")
    fake_ple.qwen38_ple_write_prefix_conv_state = _fake_ple_write

    fake_decode_fused = types.ModuleType("invariant_kernel.kernels.gdn.cute_decode_fused")
    fake_decode_fused.maybe_cute_decode_fused = lambda *args, **kwargs: None

    fake_prefill = types.ModuleType("invariant_kernel.kernels.gdn.cute_prefill")
    fake_prefill.cute_prefill_bf16_state = lambda *args, **kwargs: None
    fake_prefill.cute_prefill_bf16_single_seq = lambda *args, **kwargs: None

    fake_rec = types.ModuleType("invariant_kernel.kernels.gdn.cute_recurrent")
    fake_rec.maybe_cute_recurrent = lambda *args, **kwargs: None

    fake_split = types.ModuleType("invariant_kernel.kernels.gdn.fused_split")
    fake_split.fused_split_qkvab = lambda *args, **kwargs: None

    fake_ops = types.ModuleType("invariant_kernel.kernels.gdn.ops")
    fake_ops.gdn_l2norm = lambda *args, **kwargs: None
    fake_ops.gdn_native_chunk_synced = lambda *args, **kwargs: None

    fake_bwd = types.ModuleType("invariant_kernel.kernels.gdn.sm100_backward")
    fake_bwd.sm100_gdn_chunk_vjp = lambda *args, **kwargs: None
    fake_bwd.sm100_gdn_native_core_vjp = lambda *args, **kwargs: None

    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    monkeypatch.setattr(pk, "_warm_gdn_decode_steps", lambda *args, **kwargs: None)
    monkeypatch.setattr(pk, "_warm_causal_wy_gdn_sm100", lambda *args, **kwargs: None)
    monkeypatch.setattr(pk, "_warm_sm100_causal_conv1d", lambda *args, **kwargs: {"ok": True})
    for mod in (
        fake_ple,
        fake_decode_fused,
        fake_prefill,
        fake_rec,
        fake_split,
        fake_ops,
        fake_bwd,
    ):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    res = pk._precompile_qwen38_gdn(torch.device("cpu"), forward_only=True)
    assert res["ple_prefix_width"] == 9
    assert len(ple_calls) == 4
    # Both transposed [slots, W, C].T and contiguous [slots, C, W], with HAS_PREVIOUS False & True.
    assert any(stride[-2] == 1 and not has_prev for _, stride, has_prev, _ in ple_calls)
    assert any(stride[-2] == 1 and has_prev for _, stride, has_prev, _ in ple_calls)
    assert any(stride[-1] == 1 and not has_prev for _, stride, has_prev, _ in ple_calls)
    assert any(stride[-1] == 1 and has_prev for _, stride, has_prev, _ in ple_calls)


def test_qwen38_model_state_runtime_sleep_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager
    from invariant_kernel.integrations.vllm.qwen3_8.model_state import (
        runtime_sleep_pool_context,
    )

    entered_tags: list[str] = []

    class _FakeAllocator:
        instance = None

        def __init__(self) -> None:
            self.current_tag = "weights"

        @contextmanager
        def use_memory_pool(self, tag: str | None = None):
            prev = self.current_tag
            self.current_tag = tag or "default"
            entered_tags.append(self.current_tag)
            try:
                yield
            finally:
                self.current_tag = prev

    fake_cumem = ModuleType("vllm.device_allocator.cumem")
    fake_alloc = _FakeAllocator()
    fake_cumem.CuMemAllocator = _FakeAllocator
    monkeypatch.setitem(sys.modules, "vllm.device_allocator.cumem", fake_cumem)

    # 1) When instance is None, runtime_sleep_pool_context is a clean no-op.
    seen_inside: list[str] = []
    with runtime_sleep_pool_context(SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))):
        seen_inside.append(fake_alloc.current_tag)
    assert seen_inside == ["weights"]
    assert entered_tags == []

    # 2) Active singleton in "weights" pool transitions cleanly to "runtime" and restores.
    _FakeAllocator.instance = fake_alloc
    assert fake_alloc.current_tag == "weights"
    with runtime_sleep_pool_context(SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))):
        assert fake_alloc.current_tag == "runtime"
        # Nested invocation while already in "runtime" is an idempotent no-op.
        with runtime_sleep_pool_context():
            assert fake_alloc.current_tag == "runtime"
    assert fake_alloc.current_tag == "weights"
    assert entered_tags == ["runtime"]

    # 3) enable_sleep_mode=False leaves pool tag untouched.
    entered_tags.clear()
    with runtime_sleep_pool_context(SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False))):
        assert fake_alloc.current_tag == "weights"
    assert entered_tags == []

    # 4) Patching vllm.models.qwen4_exp.nvidia.model_state wraps __init__ idempotently.
    fake_ms = ModuleType("vllm.models.qwen4_exp.nvidia.model_state")
    init_tags: list[str] = []

    class _FakeQwen4ExpModelState:
        def __init__(self, vllm_config, model=None, encoder_cache=None, device=None) -> None:
            del vllm_config, model, encoder_cache, device
            init_tags.append(fake_alloc.current_tag)

    fake_ms.Qwen4ExpModelState = _FakeQwen4ExpModelState
    q38_worker._patch(fake_ms)
    q38_worker._patch(fake_ms)
    assert getattr(_FakeQwen4ExpModelState.__init__, "_q38_runtime_sleep_pool_patched", False) is True

    class _FakeInvariantSub(_FakeQwen4ExpModelState):
        def __init__(self, *args, **kwargs) -> None:
            cfg = kwargs.get("vllm_config", args[0] if args else None)
            with runtime_sleep_pool_context(cfg):
                super().__init__(*args, **kwargs)

    entered_tags.clear()
    cfg_on = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))
    _FakeQwen4ExpModelState(cfg_on)
    _FakeInvariantSub(cfg_on)
    assert fake_alloc.current_tag == "weights"
    assert init_tags == ["runtime", "runtime"]
    assert entered_tags == ["runtime", "runtime"]
    assert "vllm.models.qwen4_exp.nvidia.model_state" in q38_worker._TARGETS
