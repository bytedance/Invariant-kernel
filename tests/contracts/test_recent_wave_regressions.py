# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU anti-regression unit and contract tests for a pre-release optimization wave.

Covers (strictly on CPU, zero GPU usage, zero skips):
1. ``kernels/common/dist_p2p.py``:
   - Offline SM100 PTX verification of ``p2p_sys_barrier`` /
     ``_fused_p2p_barrier_reduce_kernel`` (``bar.sync`` separating all-warp
     volatile waits from Thread-0 acquire decrements, and a second ``bar.sync``
     publishing acquire ordering before peer payload loads).
   - ``p2p_reduce_slot_into`` Triton ``elem_count == 1`` specialization cache
     isolation, ``sig_bytes`` bounds fallback, and ``world_size`` validation.
   - ``SymmSlotRing.__init__`` fail-closed error on failed layout allocation.
2. ``integrations/vllm/symm_p2p.py``:
   - Exact non-associative FP32 binary-tree reduction order for world={1,2,4,8}
     and fail-closed rejection of unsupported world sizes.
   - ``SymmP2PAllReduce`` lifecycle (``close()``, empty tensor, FP32
     tree fallback, BF16 bounded-all-gather fallback, chunked ring reduction).
3. ``tools/bench_vllm_standalone.py``:
   - ``max_num_batched_tokens >= max_model_len`` whenever
     ``enable_chunked_prefill=False`` (``gemma4`` under ``--suite long32k``),
     verified against real vLLM ``SchedulerConfig``; ``qwen38`` defaults to
     ``enable_chunked_prefill=True`` without ``WholePrefillAsyncScheduler``.
   - ``qwen38`` enables ``enable_expert_parallel=True`` iff ``tp_size > 1``.
   - ``--check-zero-ulp`` flushes ``llm.reset_prefix_cache()`` between ``B=N``
     and each ``B=1`` sample so prefix caching cannot mask prefill variance.
   - ``parse_gpus`` & ``_resolve_gpu_plan`` edge cases.
4. ``tools/kernel_benchmark/scorecard.py``:
   - Model deduplication, ``diagnostic_complete reuse``, ``partial_validation``,
     malformed/zero/NaN ratios, scientific-notation CIs, and subtotal behavior.
5. ``integrations/veomni/_common.py`` & ``integrations/verl/_common.py``:
   - ``normalize_veomni_position_ids`` and multimodal text-only guard
     disambiguation for ``B in {3, 4}`` (``[3, 4, S]`` vs ``[4, 3, S]``).
   - ``validate_veomni_engine_config`` fail-closed flags and
     ``validate_explicit_cu_seqlens`` version-counter mutation invalidation.
   - ``is_qwen35_config`` / ``is_qwen38_config`` / ``native_fp32_param_groups``.
6. ``provenance/license_headers.toml`` & ``tools/apply_license_headers.py``:
   - Digest parity for recorded license texts and ``SOURCE_UPSTREAM`` linkage.
   - Local MIT license marker support in ``header_errors``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from invariant_kernel.integrations.veomni import _common as veomni_common
from invariant_kernel.integrations.verl import _common as verl_common
from invariant_kernel.integrations.vllm import symm_p2p
from invariant_kernel.kernels.common import dist_p2p
from tools import bench_vllm_standalone as bench
from tools.kernel_benchmark import scorecard

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. dist_p2p: SM100 PTX barrier ordering, Triton eq1 cache isolation, bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_p2p_sys_barrier_sm100_ptx_has_two_cta_barriers_in_order(tp_size: int) -> None:
    """Offline SM100 PTX proof: wait loops -> bar.sync -> acquire dec -> bar.sync -> peer loads."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    sig = {
        **{f"p{i}_ptr": "*bf16" for i in range(8)},
        **{f"sig{i}_ptr": "*i32" for i in range(8)},
        "out_ptr": "*bf16",
        "elem_count": "i32",
    }
    src = ASTSource(
        fn=dist_p2p._fused_p2p_barrier_reduce_kernel,
        signature=sig,
        constexprs={"RANK": 0, "TP_SIZE": tp_size, "BLOCK": 2048},
    )
    compiled = triton_compile(
        src,
        target=GPUTarget("cuda", 100, 32),
        options={"num_warps": 8, "num_stages": 1},
    )
    lines = compiled.asm["ptx"].splitlines()

    rel_lines = [i for i, ln in enumerate(lines) if "atom.global.sys.release.add" in ln]
    vol_lines = [i for i, ln in enumerate(lines) if "ld.volatile.global.b32" in ln]
    acq_lines = [i for i, ln in enumerate(lines) if "atom.global.sys.acquire.add" in ln]
    bar_lines = [i for i, ln in enumerate(lines) if "bar.sync" in ln]
    load_lines = [i for i, ln in enumerate(lines) if "ld.global.b16" in ln]

    expected_peers = tp_size - 1
    assert len(rel_lines) == expected_peers
    assert len(vol_lines) == expected_peers
    assert len(acq_lines) == expected_peers
    assert len(bar_lines) >= 2
    assert load_lines

    assert max(rel_lines) < min(vol_lines), "release signals must precede volatile waits"
    # Barrier 1 must separate ALL volatile spin loops from ALL Thread-0 acquire decrements.
    bars_between_wait_and_acq = [b for b in bar_lines if max(vol_lines) < b < min(acq_lines)]
    assert bars_between_wait_and_acq, (
        "Missing CTA bar.sync between volatile spin loops and Thread-0 acquire decrements "
        "(causes warp-scheduling deadlock on num_warps > 1)"
    )
    # Barrier 2 must separate ALL Thread-0 acquire decrements from ALL peer payload loads.
    bars_between_acq_and_load = [b for b in bar_lines if max(acq_lines) < b < min(load_lines)]
    assert bars_between_acq_and_load, (
        "Missing CTA bar.sync between Thread-0 acquire decrements and peer payload loads "
        "(violates PTX CTA happens-before ordering for warps 1..N)"
    )


def test_p2p_reduce_slot_into_isolates_triton_eq1_checks_sig_bounds_and_world_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU unit test for compiled_cache eq1 isolation, sig_bytes fallback, and world_size check."""

    class _FakePool:
        def __init__(self, world_size: int = 4, rank: int = 0) -> None:
            self.world_size = world_size
            self.rank = rank
            self.barriers: list[int] = []

        def barrier(self, channel: int = 0) -> None:
            self.barriers.append(channel)

        def ensure_capacity(self, needed_bytes: int, *, max_bytes: int | None = None) -> bool:
            return False

    class _FakeRing:
        def __init__(self, pool: _FakePool, sig_bytes: int) -> None:
            self.pool = pool
            self.sig_bytes = sig_bytes
            self.sig_peers_8 = tuple(torch.zeros((max(1, sig_bytes // 4),), dtype=torch.int32) for _ in range(8))
            self.compiled_cache: dict[tuple[Any, ...], Any] = {}
            self.quiesces: list[int] = []
            self._peers = tuple(torch.zeros((16,), dtype=torch.bfloat16) for _ in range(8))

        def slot_peers_8(self, slot: int, dtype: torch.dtype = torch.bfloat16):
            del slot, dtype
            return self._peers

        def quiesce_graph_slot(self, *, channel: int = 1) -> None:
            self.quiesces.append(channel)

    # SymmSlotRing.__init__ must fail closed instead of leaving an unallocated ring.
    with pytest.raises(RuntimeError, match="SymmSlotRing failed to allocate layout"):
        dist_p2p.SymmSlotRing(_FakePool(), slot_bytes=4096, sig_bytes=4096)

    compile_calls: list[tuple[str, int, int]] = []
    cached_calls: list[tuple[str, int, int]] = []

    def _make_fake_kernel(tag: str):
        class _Compiled:
            def __init__(self, compiled_elem: int) -> None:
                self.compiled_elem = compiled_elem

            def __getitem__(self, grid):
                def _launch(*args):
                    cached_calls.append((tag, self.compiled_elem, int(args[-1])))
                return _launch

        class _Kernel:
            def __getitem__(self, grid):
                def _compile_and_run(*args, **kwargs):
                    elem_count = int(args[-1])
                    compile_calls.append((tag, elem_count, int(kwargs["BLOCK"])))
                    return _Compiled(elem_count)
                return _compile_and_run

        return _Kernel()

    monkeypatch.setattr(dist_p2p, "_fused_p2p_barrier_reduce_kernel", _make_fake_kernel("1shot"))
    monkeypatch.setattr(dist_p2p, "_p2p_tree_reduce_kernel", _make_fake_kernel("p2p"))

    # Unsupported world_size must fail closed.
    bad_ring = _FakeRing(_FakePool(world_size=3), sig_bytes=4096)
    with pytest.raises(ValueError, match="world_size in \\(2, 4, 8\\)"):
        dist_p2p.p2p_reduce_slot_into(bad_ring, 0, torch.empty((16,), dtype=torch.bfloat16), 1, 16, is_capturing=False)

    # elem_count == 1 must compile into a separate cache slot from elem_count == 7
    # (Triton specializes scalar arg == 1 as constexpr, altering the compiled ABI).
    ring = _FakeRing(_FakePool(world_size=4), sig_bytes=4096)
    out = torch.empty((16,), dtype=torch.bfloat16)
    dist_p2p.p2p_reduce_slot_into(ring, 0, out[:1], 1, 1, is_capturing=False)
    dist_p2p.p2p_reduce_slot_into(ring, 0, out[:7], 1, 7, is_capturing=False)
    dist_p2p.p2p_reduce_slot_into(ring, 0, out[:9], 1, 9, is_capturing=False)
    assert [c[:2] for c in compile_calls] == [("1shot", 1), ("1shot", 7)]
    assert cached_calls == [("1shot", 7, 9)]

    # Same eq1 isolation under 2-step CUDA Graph capture path (plus quiesce barrier).
    compile_calls.clear()
    cached_calls.clear()
    dist_p2p.p2p_reduce_slot_into(ring, 2, out[:1], 1, 1, is_capturing=True)
    dist_p2p.p2p_reduce_slot_into(ring, 2, out[:7], 1, 7, is_capturing=True)
    dist_p2p.p2p_reduce_slot_into(ring, 2, out[:9], 1, 9, is_capturing=True)
    assert [c[:2] for c in compile_calls] == [("p2p", 1), ("p2p", 7)]
    assert cached_calls == [("p2p", 7, 9)]
    assert ring.quiesces == [1, 1, 1]

    # Small sig_bytes (< nctas * world_size * 4) must fall back to 2-step pool.barrier
    # instead of writing OOB into the signal pad.
    compile_calls.clear()
    tiny_sig_pool = _FakePool(world_size=8)
    tiny_sig_ring = _FakeRing(tiny_sig_pool, sig_bytes=256)  # holds at most 8 CTAs for world=8
    big_out = torch.empty((40960,), dtype=torch.bfloat16)  # 20 CTAs @ BLOCK=2048 > 8
    dist_p2p.p2p_reduce_slot_into(tiny_sig_ring, 0, big_out, 1, 40960, is_capturing=False)
    assert [c[0] for c in compile_calls] == ["p2p"]
    assert tiny_sig_pool.barriers == [0]


# ---------------------------------------------------------------------------
# 2. Shared vLLM SymmP2PAllReduce CPU unit tests
# ---------------------------------------------------------------------------


def test_symm_p2p_fp32_tree_and_lifecycle_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify exact non-associative FP32 binary-tree order: ((l0+l1)+(l2+l3)) != (((l0+l1)+l2)+l3).
    a = torch.tensor([1e16, -1e16, 1.0, 2.0], dtype=torch.float32).view(4, 1)
    out4 = torch.empty((1,), dtype=torch.float32)
    symm_p2p._canonical_fp32_tree_reduce(a, out4)
    expected4 = (a[0] + a[1]) + (a[2] + a[3])
    assert torch.equal(out4, expected4)

    a8 = torch.tensor([1e16, -1e16, 1.0, 2.0, 1e16, -1e16, 4.0, 8.0], dtype=torch.float32).view(8, 1)
    out8 = torch.empty((1,), dtype=torch.float32)
    symm_p2p._canonical_fp32_tree_reduce(a8, out8)
    assert float(out8.item()) == 15.0

    for bad_w in (0, 3, 5, 6):
        with pytest.raises(ValueError, match="Unsupported FP32 tree world_size"):
            symm_p2p._canonical_fp32_tree_reduce(torch.zeros((bad_w, 2)), torch.empty((2,)))

    # SymmP2PAllReduce rejects unsupported TP sizes and supports fallback + close lifecycle.
    with pytest.raises(ValueError, match="world_size in"):
        symm_p2p.SymmP2PAllReduce(None, torch.device("cpu"), world_size=3)

    comm = symm_p2p.SymmP2PAllReduce(None, torch.device("cpu"), world_size=4)
    assert comm._ring is None
    assert comm.should_custom_ar(torch.empty((2, 4), dtype=torch.bfloat16)) is False  # CPU tensor

    # Empty tensor returns immediately with zero collective calls.
    empty = torch.empty((0, 4), dtype=torch.bfloat16)
    assert comm.all_reduce(empty).shape == (0, 4)
    assert comm.calls == 0

    # FP32 all_gather + canonical FP32 tree reduce path.
    def _fake_ag(dst: torch.Tensor, src: torch.Tensor, group: Any = None) -> None:
        del group
        for r in range(dst.shape[0]):
            dst[r].copy_(src * (r + 1))

    monkeypatch.setattr(symm_p2p, "_ALL_GATHER_FN", _fake_ag)
    fp32_in = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    fp32_out = comm.all_reduce(fp32_in)
    assert torch.equal(fp32_out, fp32_in * 10.0)
    assert comm.calls == 1

    # BF16 bounded_all_gather_fallback path when _ring is None.
    bf16_calls: list[tuple[int, int, int]] = []

    def _fake_fallback(out_2d, *, m, n, world_size, group, all_gather_fn, reduce_fn):
        del group, all_gather_fn, reduce_fn
        bf16_calls.append((m, n, world_size))
        out_2d.mul_(world_size)

    monkeypatch.setattr(symm_p2p, "bounded_all_gather_fallback", _fake_fallback)
    bf16_in = torch.ones((3, 8), dtype=torch.bfloat16)
    bf16_out = comm.all_reduce(bf16_in)
    assert bf16_calls == [(3, 8, 4)]
    assert torch.equal(bf16_out, torch.full((3, 8), 4.0, dtype=torch.bfloat16))

    # close() disables communicator cleanly.
    comm.close()
    assert comm.disabled is True
    with pytest.raises(RuntimeError, match="closed"):
        comm.all_reduce(bf16_in)


# ---------------------------------------------------------------------------
# 3. tools/bench_vllm_standalone.py engine-config & parity anti-regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_profile", ["qwen35", "gemma4", "qwen38"])
def test_bench_vllm_standalone_scheduler_config_and_qwen38_ep_parity(model_profile: str) -> None:
    """Every planned long32k engine config must satisfy vLLM SchedulerConfig + Q38 EP rules."""
    parser = bench.build_parser()
    args = parser.parse_args(
        ["--model-profile", model_profile, "--arm", "both", "--suite", "long32k", "--dry-run"]
    )
    plan = bench.build_benchmark_plan(args)

    try:
        from vllm.config import SchedulerConfig
    except ImportError:
        SchedulerConfig = None

    for case in plan["cases"]:
        for arm_label in ("stock", "invariant"):
            ek = case["arms"][arm_label]["engine_kwargs"]
            if not ek["enable_chunked_prefill"]:
                assert ek["max_num_batched_tokens"] >= ek["max_model_len"], (
                    f"{model_profile}/{arm_label}/{case['case_id']}: "
                    f"max_num_batched_tokens={ek['max_num_batched_tokens']} < "
                    f"max_model_len={ek['max_model_len']} with chunked prefill disabled"
                )
            if SchedulerConfig is not None:
                sc = SchedulerConfig(
                    max_num_batched_tokens=ek["max_num_batched_tokens"],
                    max_num_seqs=ek["max_num_seqs"],
                    max_model_len=ek["max_model_len"],
                    enable_chunked_prefill=ek["enable_chunked_prefill"],
                    is_encoder_decoder=False,
                )
                assert sc.max_num_batched_tokens >= sc.max_num_seqs
            if model_profile == "qwen38":
                assert ek.get("enable_expert_parallel") is True
                assert ek["enable_chunked_prefill"] is True
                assert "scheduler_cls" not in ek
            else:
                assert "enable_expert_parallel" not in ek

    # Qwen3.8 with explicit --tp 1 must NOT force enable_expert_parallel.
    q38_tp1 = bench.build_engine_config(
        parser.parse_args(["--model-profile", "qwen38", "--tp", "1", "--arm", "invariant", "--dry-run"])
    )
    assert "enable_expert_parallel" not in q38_tp1["engine_kwargs"]


def test_bench_vllm_standalone_zero_ulp_flushes_prefix_cache_between_bn_and_b1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--check-zero-ulp must reset prefix cache so B=1 does not reuse B=N's cached prefill."""
    events: list[str] = []

    class _FakeLLM:
        def __init__(self, **kwargs):
            del kwargs

        def get_tokenizer(self):
            return SimpleNamespace(vocab_size=32000)

        def reset_prefix_cache(self):
            events.append("reset_prefix_cache")

        def generate(self, prompts, sampling_params):
            del sampling_params
            events.append(f"generate:{len(prompts)}")
            outs = []
            for p in prompts:
                tids = [101, 102]
                lps = [{101: SimpleNamespace(logprob=-0.5)}, {102: SimpleNamespace(logprob=-0.25)}]
                outs.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=tids, logprobs=lps)]))
            return outs

    class _FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_vllm = SimpleNamespace(LLM=_FakeLLM, SamplingParams=_FakeSamplingParams)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    parser = bench.build_parser()
    args = parser.parse_args(
        [
            "--model", "/tmp/fake-qwen35",
            "--arm", "invariant",
            "--batch-size", "4",
            "--prompt-len", "64",
            "--gen-len", "2",
            "--max-model-len", "256",
            "--check-zero-ulp",
            "--parity-samples", "2",
            "--warmup-iters", "0",
            "--bench-iters", "1",
            "--cache-root", "/tmp/nonexistent-cache-root-xyz",
        ]
    )
    report = bench._run_single_arm_single_case(args)
    assert report["status"] == "ok"
    assert report["zero_ulp_parity"]["passed"] is True
    # Must run B=4 batch, then reset_prefix_cache before EACH B=1 parity check.
    assert events[:5] == [
        "generate:4",
        "reset_prefix_cache",
        "generate:1",
        "reset_prefix_cache",
        "generate:1",
    ]


def test_bench_vllm_standalone_parse_gpus_and_gpu_plan_edge_cases() -> None:
    assert bench.parse_gpus(None) is None
    assert bench.parse_gpus(" 6 , 7 ") == [6, 7]
    for bad in ("", " , ", "abc", "-1", "0,0"):
        with pytest.raises(ValueError, match="--gpus"):
            bench.parse_gpus(bad)

    parser = bench.build_parser()
    # 6 GPUs with TP=4 and --arm both (< 2*4) falls back to sequential on GPUs 0..3.
    args = parser.parse_args(
        ["--model-profile", "qwen38", "--arm", "both", "--gpus", "0,1,2,3,4,5", "--dry-run"]
    )
    plan = bench.build_benchmark_plan(args)
    assert plan["execution_mode"] == "sequential"
    assert plan["gpu_assignments"] == {"stock": "0,1,2,3", "invariant": "0,1,2,3"}


# ---------------------------------------------------------------------------
# 4. tools/kernel_benchmark/scorecard.py edge cases
# ---------------------------------------------------------------------------


def test_scorecard_deduplicates_models_handles_reuse_partial_validation_and_sci_ci(
    tmp_path: Path,
) -> None:
    assert scorecard.parse_models_arg("qwen35, gemma4, qwen35, gemma4") == ("qwen35", "gemma4")
    with pytest.raises(ValueError, match="--models"):
        scorecard.parse_models_arg(" , , ")
    with pytest.raises(ValueError, match="unknown tier"):
        scorecard.collect_scorecard(tmp_path, tier="bogus")

    report_md = "\n".join(
        [
            "# Kernel benchmark report: qwen35_moe",
            "",
            "## Coverage summary",
            "",
            "- required cells: 5; done: 2; failed: 1; missing: 2; complete: False",
            "",
            "### moe / qwen35 / instance `default` (test) / F+B / prefill",
            "",
            "| M | length | conc | candidate | cand us | base us | ratio | 95% CI | resolution | pairs | cand mem MiB | base mem MiB | mem ratio | fidelity mae/cos/max | validation | status |",
            "|" + "---|" * 16,
            "| 1024 | 1024 | 1 | `cand` | 10.00 | 10.00 | 1.0000 | [9.95e-01, 1.01e+00] | unresolved | 1 | 4.00 | 4.00 | 1.0000 | 0/1/0 | full_output_round0 | diagnostic_complete reuse |",
            "| 4096 | 4096 | 1 | `cand` | 20.00 | 20.00 | 1.0200 | [1.0100, 1.0300] | unresolved | 1 | 8.00 | 8.00 | 1.0000 | 0/1/0 | partial_validation | diagnostic_complete |",
            "| 8192 | 8192 | 1 | `cand` | 30.00 | 30.00 | 0.0000 | [0.0000, 0.0000] | unresolved | 1 | - | - | - | - | full_output_round0 | diagnostic_complete |",
            "| 16384 | 16384 | 1 | `cand` | - | - | - | - | - | - | - | - | - | - | - | failed |",
            "| 32768 | 32768 | 1 | `cand` | - | - | - | - | - | - | - | - | - | - | - | missing |",
        ]
    )
    parsed = scorecard.parse_report_markdown(report_md, model_hint="qwen35", family_hint="moe")
    assert parsed["measured"] == 1  # only the complete non-partial positive-ratio reuse row
    assert parsed["pass_1015"] == 1  # scientific-notation CI [0.995, 1.01] parsed cleanly
    assert parsed["failed"] == 4  # partial_validation + zero ratio + failed + missing

    # Duplicate models passed directly to collect_scorecard must not double-count or duplicate rows.
    for fam in ("moe", "linear"):
        p = tmp_path / "qwen35_fast" / fam / "report.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report_md.replace("qwen35_moe", f"qwen35_{fam}"), encoding="utf-8")

    data = scorecard.collect_scorecard(tmp_path, tier="fast", models=("qwen35", "qwen35"))
    assert data["models"] == ["qwen35"]
    assert len(data["rows"]) == 2
    assert data["total"]["measured"] == 2
    md = scorecard.render_scorecard_markdown(data)
    assert md.count("`qwen35_moe`") == 1
    assert md.count("**SUBTOTAL**") == 1


# ---------------------------------------------------------------------------
# 5. VeOmni & VeRL _common.py edge cases
# ---------------------------------------------------------------------------


def test_veomni_position_ids_disambiguation_for_microbatch_3_and_4() -> None:
    # Microbatch B=4 with VeOmni batch-first [B=4, 3, S] vs HF channel-first [3, B=4, S].
    seq_len = 16
    veomni_bf = torch.arange(4 * 3 * seq_len).view(4, 3, seq_len)
    hf_cf = torch.arange(3 * 4 * seq_len).view(3, 4, seq_len)

    norm_bf = veomni_common.normalize_veomni_position_ids(veomni_bf, batch_size=4)
    assert norm_bf.shape == (4, seq_len)
    assert torch.equal(norm_bf, veomni_bf[:, 0, :])

    norm_cf = veomni_common.normalize_veomni_position_ids(hf_cf, batch_size=4)
    assert norm_cf.shape == (4, seq_len)
    assert torch.equal(norm_cf, hf_cf[0])

    # Multimodal text-only guard must NOT transpose [3, B=4, S] into [4, 3, S],
    # and MUST transpose [B=4, 3, S] into [3, B=4, S].
    seen_pos_shapes: list[tuple[int, ...]] = []

    class _FakeLangModel(torch.nn.Module):
        def forward(self, input_ids=None, position_ids=None, **kwargs):
            del input_ids, kwargs
            seen_pos_shapes.append(tuple(position_ids.shape))
            return {"last_hidden_state": torch.zeros((4, seq_len, 8))}

    class _FakeInner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = torch.nn.Linear(4, 4)
            self.visual.requires_grad_(False)
            self.language_model = _FakeLangModel()
            self.embed = torch.nn.Embedding(32, 8)
            self.config = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=None))

        def get_input_embeddings(self):
            return self.embed

        def forward(self, *args, **kwargs):
            raise AssertionError("original multimodal forward should be bypassed when vision frozen")

    class _FakeWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeInner()

    spec = veomni_common.VeOmniModelSpec(
        model_label="Test",
        attr_prefix="_test",
        candidate_name="test",
        log_prefix="TEST",
        selected_logprob_provider="test",
        is_target_config=lambda _c: True,
        text_model_fn=lambda m: m.model.language_model,
        active_rows_var=None,
        prepare_rows_fn=lambda *a, **kw: None,
        row_validator=lambda *a, **kw: None,
        install_forward_fn=lambda *a, **kw: {},
        wrap_text_only_output_fn=lambda _s, out: out,
        num_experts=8,
        expected_a_log_count=0,
        expected_a_log_scalars=0,
        rows_kwarg="_test_rows",
        publication_patch_attr="_test_pub",
        pop_mm_keys=("qwen4_exp_position_ids_layout",),
    )
    wrapper = _FakeWrapper()
    veomni_common.install_veomni_multimodal_text_only_guard(wrapper, spec)
    input_ids = torch.zeros((4, seq_len), dtype=torch.long)

    # Case 1: already channel-first [3, B=4, S] -> stays (3, 4, S)
    wrapper.model(input_ids=input_ids, position_ids=hf_cf)
    # Case 2: VeOmni batch-first [B=4, 3, S] -> transposed to (3, 4, S)
    wrapper.model(input_ids=input_ids, position_ids=veomni_bf)
    # Case 3: explicit batch_first hint with [B=4, 4, S] -> transposed to (4, 4, S)
    explicit_bf = torch.zeros((4, 4, seq_len), dtype=torch.long)
    wrapper.model(
        input_ids=input_ids,
        position_ids=explicit_bf,
        qwen4_exp_position_ids_layout="batch_first",
    )
    assert seen_pos_shapes == [(3, 4, seq_len), (3, 4, seq_len), (4, 4, seq_len)]


def test_veomni_validate_engine_config_and_cu_seqlens_version_invalidation() -> None:
    spec = veomni_common.VeOmniModelSpec(
        model_label="TestModel",
        attr_prefix="_t",
        candidate_name="test",
        log_prefix="TEST",
        selected_logprob_provider="test",
        is_target_config=lambda _c: True,
        text_model_fn=lambda m: m,
        active_rows_var=None,
        prepare_rows_fn=lambda *a, **kw: None,
        row_validator=lambda *a, **kw: None,
        install_forward_fn=lambda *a, **kw: {},
        wrap_text_only_output_fn=lambda _s, out: out,
        num_experts=16,
        expected_a_log_count=0,
        expected_a_log_scalars=0,
        rows_kwarg="_rows",
        publication_patch_attr="_pub",
    )

    def _make_engine(**overrides):
        ec = SimpleNamespace(
            expert_parallel_size=1,
            ulysses_parallel_size=1,
            use_fused_kernels=False,
            pad_to_length=False,
            router_replay=SimpleNamespace(mode="disabled"),
        )
        mc = SimpleNamespace(use_fused_kernels=False, use_liger=False)
        for k, v in overrides.items():
            if hasattr(ec, k):
                setattr(ec, k, v)
            else:
                setattr(mc, k, v)
        return SimpleNamespace(engine_config=ec, model_config=mc)

    veomni_common.validate_veomni_engine_config(_make_engine(), spec)
    for bad_kw, match in (
        ({"expert_parallel_size": 2}, "expert_parallel_size=1"),
        ({"ulysses_parallel_size": 2}, "Ulysses"),
        ({"use_fused_kernels": True}, "use_fused_kernels=false"),
        ({"use_liger": True}, "use_liger=false"),
        ({"pad_to_length": True}, "pad_to_length=false"),
        ({"router_replay": SimpleNamespace(mode="record")}, "router_replay"),
    ):
        with pytest.raises(RuntimeError, match=match):
            veomni_common.validate_veomni_engine_config(_make_engine(**bad_kw), spec)

    # validate_explicit_cu_seqlens must invalidate its version cache upon in-place mutation.
    rows = SimpleNamespace()
    expected = torch.tensor([0, 4, 8], dtype=torch.int32)
    explicit = torch.tensor([0, 4, 8], dtype=torch.int32)
    veomni_common.validate_explicit_cu_seqlens(explicit, expected, rows=rows, model_label="Test")
    veomni_common.validate_explicit_cu_seqlens(explicit, expected, rows=rows, model_label="Test")
    explicit[1] = 5  # bumps tensor._version in place
    with pytest.raises(RuntimeError, match="disagreeing with validated rows"):
        veomni_common.validate_explicit_cu_seqlens(explicit, expected, rows=rows, model_label="Test")


def test_verl_common_config_predicates_and_fp32_guard_cpu() -> None:
    assert verl_common.is_qwen35_config(SimpleNamespace(model_type="qwen3_5_moe")) is True
    assert verl_common.is_qwen35_config(SimpleNamespace(text_config=SimpleNamespace(model_type="qwen3_5_moe_text"))) is True
    assert verl_common.is_qwen35_config(SimpleNamespace(config=SimpleNamespace(model_type="qwen4_exp"))) is False
    assert verl_common.is_qwen38_config(SimpleNamespace(config=SimpleNamespace(model_type="qwen4_exp"))) is True
    assert verl_common.is_qwen38_config(SimpleNamespace(model_type="gemma4")) is False

    bf16_param = torch.nn.Parameter(torch.zeros((4,), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="unrounded FP32 Parameters"):
        with verl_common.native_fp32_param_groups([bf16_param]):
            pass


# ---------------------------------------------------------------------------
# 6. provenance/license_headers.toml & apply_license_headers integrity
# ---------------------------------------------------------------------------


def test_provenance_license_headers_toml_digests_and_mit_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tomllib.loads((REPO_ROOT / "provenance/license_headers.toml").read_text(encoding="utf-8"))
    assert cfg["schema_version"] == 1

    for lt in cfg["license_texts"]:
        path = REPO_ROOT / lt["path"]
        assert path.is_file(), f"Missing recorded license text: {lt['path']}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == lt["distributed_sha256"], f"Digest mismatch for {lt['path']}"

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import apply_license_headers as lh

    for src in cfg["sources"]:
        if "license_file" in src:
            lpath = REPO_ROOT / src["license_file"]
            assert lpath.is_file(), f"Missing recorded source license: {src['license_file']}"
            actual = hashlib.sha256(lpath.read_bytes()).hexdigest()
            assert actual == src["license_sha256"], f"Digest mismatch for {src['license_file']}"
        for rel in src.get("derived_files", []):
            assert (REPO_ROOT / rel).is_file(), f"Missing derived_file: {rel}"
            assert rel in lh.SOURCE_UPSTREAM, f"derived_file {rel} missing from SOURCE_UPSTREAM"

    # Verify local MIT license files are validated cleanly without KeyError.
    mit_license = tmp_path / "LICENSES/MIT.txt"
    mit_license.parent.mkdir(parents=True)
    mit_license.write_text("MIT License\nPermission is hereby granted, free of charge...\n")
    target = tmp_path / "pkg/derived.py"
    target.parent.mkdir(parents=True)
    local_mit = lh.Upstream("local-mit", "MIT", "the MIT License", "LICENSES/MIT.txt", ("Copyright Example",))
    monkeypatch.setattr(lh, "ROOT", tmp_path)
    monkeypatch.setitem(lh.SOURCE_UPSTREAM, "pkg/derived.py", local_mit)
    header = lh.build_header("modified", local_mit, "#", modified_date="2026-11-22")
    assert lh.header_errors(target, header + "pass\n") == []
