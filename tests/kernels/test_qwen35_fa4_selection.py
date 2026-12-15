# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""The two attention frontends freeze one process-wide R512 forward family."""
import importlib
import sys

import pytest


def _fresh_import_config(monkeypatch, **settings):
    for key in (
        "BATCH_INVARIANT_QWEN35_ATTENTION_BACKEND",
        "BATCH_INVARIANT_QWEN35_ATTENTION_REGION",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delitem(
        sys.modules,
        "invariant_kernel.kernels.qwen35.attention_config",
        raising=False,
    )
    return importlib.import_module("invariant_kernel.kernels.qwen35.attention_config")


def test_fa4_region_frozen_across_environment_changes(monkeypatch):
    c = _fresh_import_config(monkeypatch)
    assert c.QWEN35_ATTENTION_BACKEND == "fa4"
    assert c.qwen35_attention_region_size() == 512
    monkeypatch.setenv("BATCH_INVARIANT_QWEN35_ATTENTION_BACKEND", "fa2")
    monkeypatch.setenv("BATCH_INVARIANT_QWEN35_ATTENTION_REGION", "256")
    assert c.QWEN35_ATTENTION_BACKEND == "fa4"
    assert c.qwen35_attention_region_size() == 512


def test_retired_provider_and_region_env_flags_are_ignored(monkeypatch):
    c = _fresh_import_config(
        monkeypatch,
        BATCH_INVARIANT_QWEN35_ATTENTION_BACKEND="fa2",
        BATCH_INVARIANT_QWEN35_ATTENTION_REGION="256",
    )
    assert c.QWEN35_ATTENTION_BACKEND == "fa4"
    assert c.QWEN35_ATTENTION_REGION == 512
    assert c.qwen35_attention_region_size() == 512


def test_explicit_python_region_argument_and_workspace_autosizing():
    from invariant_kernel.kernels.qwen35 import attention_config as c
    from invariant_kernel.kernels.qwen35.attention import qwen35_attention_workspace_bytes

    assert c.qwen35_attention_region_size(256) == 256
    assert c.qwen35_attention_region_size(512) == 512
    ws = qwen35_attention_workspace_bytes(4, 4096, region_size=512)
    assert ws >= 8 * 4 * 16 * 257 * 4 and ws % 256 == 0
    assert qwen35_attention_workspace_bytes() >= (256 << 20)


def test_invalid_region_fails_closed():
    from invariant_kernel.kernels.qwen35 import attention_config as c

    with pytest.raises(RuntimeError, match="Unsupported frozen Qwen3.5 attention region"):
        c.qwen35_attention_region_size(768)


def test_qwen35_attention_graph_exact_required_and_pair_validation(tmp_path):
    """FA4 4.0.0b39 unified HD256 bwd uses non-deterministic TMA reduce_add when
    deterministic=False, so B/F+B relax full-output Graph exactness while F_inference,
    F_training, and F+B forward output 0 (`o`) remain strictly 0-ULP enforced.
    """
    import math
    from tools.kernel_benchmark import attention as q35_attn
    from tools.kernel_benchmark import runner

    for length in (1024, 327680, 393216, 524288):
        base = {
            "family": "attention",
            "model": "qwen35",
            "instance": "train",
            "phase": "prefill",
            "concurrency": 1,
            "length": length,
        }
        assert q35_attn.graph_exact_required({**base, "mode": "F_inference", "instance": "rollout"}) is True
        assert q35_attn.graph_exact_required({**base, "mode": "F_training"}) is True
        assert q35_attn.graph_exact_required({**base, "mode": "B"}) is False
        assert q35_attn.graph_exact_required({**base, "mode": "F+B"}) is False
        assert runner.graph_exact_required({**base, "mode": "F+B"}) is False
        assert runner.graph_exact_required({**base, "mode": "F_training"}) is True

    def make_receipt(m, arm, *, exact_flags=None):
        out = tmp_path / f"{m['case']['mode']}_{m['case']['length']}_{arm}.pt"
        out.write_bytes(b"q35")
        expected = runner.expected_outputs(m["case"], m["arms"][arm]["provider"])
        totals = [math.prod(o["shape"]) * runner.DTYPE_BYTES[o["dtype"]] for o in expected]
        if exact_flags is None:
            exact_flags = [True] * len(totals)
        return {
            "schema_version": 1,
            "status": "measured",
            "manifest_sha256": runner.digest(m),
            "arm": arm,
            "round": 0,
            "stage": "complete",
            "case": m["case"],
            "scope": "CPU fixture",
            "route": {},
            "loaded_sources": {},
            "cache_policy": "cold_l2",
            "input_sha256": "1" * 64,
            "output_validation": "saved_for_fidelity",
            "output_path": str(out),
            "output_sha256": runner.sha256(out),
            "output_digest": ("c" if arm == "candidate" else "b") * 64,
            "output_contract": expected,
            "verified_files": m["arms"][arm]["files"],
            "provider_file": "/dummy.py",
            "runtime": {
                k: "same"
                for k in (
                    "python",
                    "versions",
                    "torch_path",
                    "torch_sha256",
                    "cuda",
                    "device",
                    "capability",
                    "visible_devices",
                )
            },
            "measurement": {
                "samples_ms": [2.0 if arm == "candidate" else 1.0] * m["measurement"]["samples"],
                "invocations_per_sample": 1,
                "graph_exact_required": runner.graph_exact_required(m["case"]),
                "timing_scope": "test",
                "memory": {
                    k: 0
                    for k in (
                        "pre_capture_allocated",
                        "capture_peak_allocated",
                        "post_capture_allocated",
                        "reserved_bytes",
                        "scope",
                    )
                },
                "kernel_names": [arm],
                "changed_input_graph": [
                    {"exact": flag, "equal": n if flag else n - 1, "total": n}
                    for flag, n in zip(exact_flags, totals)
                ],
                "cache": {"policy": "cold_l2", "flush_bytes": 200, "l2_bytes": 100},
            },
        }

    # F+B at 512K: non-deterministic dQ (output 1) is admitted when forward o (output 0) is exact.
    m_fb = q35_attn.template(mode="F+B")
    m_fb["case"]["length"] = 524288
    m_fb["arms"]["candidate"]["files"] = {"/dummy.py": "0" * 64}
    m_fb["arms"]["baseline"]["files"] = {"/dummy.py": "0" * 64}
    m_fb["measurement"]["invocations_per_sample"] = 1
    cand_fb = make_receipt(m_fb, "candidate", exact_flags=[True, False, True, True, True])
    base_fb = make_receipt(m_fb, "baseline")
    runner.validate_pair(m_fb, cand_fb, base_fb, 0)

    # F+B at 512K: forward output 0 (o) mismatch MUST still be rejected.
    bad_fwd_fb = make_receipt(m_fb, "candidate", exact_flags=[False, True, True, True, True])
    with pytest.raises(ValueError, match="candidate forward Graph validation failed in F\\+B"):
        runner.validate_pair(m_fb, bad_fwd_fb, base_fb, 0)

    # F_training at 512K: all outputs (o, lse) MUST remain strictly exact.
    m_ft = q35_attn.template(mode="F_training")
    m_ft["case"]["length"] = 524288
    m_ft["arms"]["candidate"]["files"] = {"/dummy.py": "0" * 64}
    m_ft["arms"]["baseline"]["files"] = {"/dummy.py": "0" * 64}
    m_ft["measurement"]["invocations_per_sample"] = 1
    bad_ft = make_receipt(m_ft, "candidate", exact_flags=[True, False])
    base_ft = make_receipt(m_ft, "baseline")
    with pytest.raises(ValueError, match="candidate Graph validation failed"):
        runner.validate_pair(m_ft, bad_ft, base_ft, 0)


def test_sm100_decode_plan_evict_wave_and_fold_policy():
    from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import (
        select_sm100_decode_fold_k0,
        select_sm100_decode_plan,
    )

    # Default cells keep _EVICT_FIRST=True; only >= 4 GiB 512+-split 3-wave disables it.
    for batch, cap in (
        (1, 262144),
        (8, 65536),
        (8, 131072),
        (32, 32768),
        (32, 65536),
        (128, 4096),
        (128, 8192),
        (128, 16384),
        (256, 4096),
        (256, 8192),
    ):
        assert select_sm100_decode_plan(batch, cap, cap // 512, sm_count=148)[10] is True

    # High-batch variant=4 staging (k_stages=3 for B>=200, k_stages=2 for B<200, maxreg_w45=0).
    p_256_4k = select_sm100_decode_plan(256, 4096, 8, sm_count=148)
    assert p_256_4k[0] == 4 and p_256_4k[1] == 3 and p_256_4k[5] == 0 and p_256_4k[6] == 1
    p_256_8k = select_sm100_decode_plan(256, 8192, 16, sm_count=148)
    assert p_256_8k[0] == 4 and p_256_8k[1] == 3 and p_256_8k[5] == 0 and p_256_8k[6] == 1
    p_128_16k = select_sm100_decode_plan(128, 16384, 32, sm_count=148)
    assert p_128_16k[0] == 4 and p_128_16k[1] == 2 and p_128_16k[5] == 0 and p_128_16k[6] == 1

    # B=8 KV=131K keeps 1-wave nc=9 + evict_kv=True; KV=262K scales to 3-wave nc=27 + evict_kv=False.
    p_8_131k = select_sm100_decode_plan(8, 131072, 256, sm_count=148)
    assert p_8_131k[6] == 9 and p_8_131k[10] is True
    p_8_262k = select_sm100_decode_plan(8, 262144, 512, sm_count=148)
    assert p_8_262k[6] == 27 and p_8_262k[10] is False

    # Prefix fold at nc=2 >= 2 GiB KV working set (B=32 kv=32K/65K).
    assert select_sm100_decode_fold_k0(32, 32768, 64, 2, 3) == 32
    assert select_sm100_decode_fold_k0(32, 65536, 128, 2, 3) == 64
    assert select_sm100_decode_fold_k0(32, 16384, 32, 2, 3) == 0
    assert select_sm100_decode_fold_k0(8, 262144, 512, 27, 3) == 0
