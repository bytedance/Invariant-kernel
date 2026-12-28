# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Plus-1 / non-power-of-2 eligibility, route-assertion, parity, and canary contracts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from _kbench_helpers import BENCH_DIR, REPO_ROOT, dry_run_args, dry_run_host
from tools.kernel_benchmark import campaign
from tools.kernel_benchmark.__main__ import build_parser
from tools.kernel_benchmark.contract import write_json

_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 0)
_REQUIRE_SM100 = pytest.mark.skipif(not _HAS_SM100, reason="SM100/B200 CUDA required")

_PLUS1_LENGTHS = (193, 513, 1025, 8193, 16385, 35818)
_GEMMA4_BWD_PLUS1_LENGTHS = (193, 513, 1025, 8193, 16385)
_GEMMA4_SWA_BWD_PLUS1_LENGTHS = (16, 193, 513, 1025, 8193, 16385)


def _tier_lengths(lengths: tuple[int, ...], default: tuple[int, ...]) -> list:
    """Keep 2 representative ``+1`` lengths in default; mark the rest ``full``."""
    default_set = set(default)
    return [
        n if n in default_set else pytest.param(n, marks=pytest.mark.full)
        for n in lengths
    ]


def _tier_cases(cases: tuple[tuple, ...], default: tuple[tuple, ...]) -> list:
    """Keep representative multi-axis cases in default; mark the rest ``full``."""
    default_set = set(default)
    return [
        case if case in default_set else pytest.param(*case, marks=pytest.mark.full)
        for case in cases
    ]


_PLUS1_LENGTHS_TIERED = _tier_lengths(_PLUS1_LENGTHS, (193, 1025))
_PLUS1_MOE_CUTOFF_2048_TIERED = _tier_lengths(_PLUS1_LENGTHS, (193, 8193))
_GEMMA4_BWD_PLUS1_LENGTHS_TIERED = _tier_lengths(_GEMMA4_BWD_PLUS1_LENGTHS, (193, 1025))
_GEMMA4_SWA_BWD_PLUS1_LENGTHS_TIERED = _tier_lengths(_GEMMA4_SWA_BWD_PLUS1_LENGTHS, (16, 1025))


from _shared.numerics import diff_bits as _diff_bits
from _shared.numerics import cosine_f64 as _cosine_f64

def _parse_cuda_merge_modes(cu_path: Path, entry_fn: str) -> dict[int, int | None]:
    """Parse ``if (mode == M [&& splits <= CAP])`` branches inside ``entry_fn``."""
    text = cu_path.read_text(encoding="utf-8")
    start = text.find(entry_fn)
    assert start != -1, f"{entry_fn} not found in {cu_path}"
    brace = text.find("{", start)
    assert brace != -1, f"opening brace for {entry_fn} not found in {cu_path}"
    depth = 0
    end = brace
    for idx in range(brace, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    body = text[brace:end]
    handled: dict[int, int | None] = {}
    pattern = re.compile(
        r"if\s*\(\s*mode\s*==\s*(\d+)(?:\s*&&\s*splits\s*<=\s*(\d+))?\s*\)"
    )
    for match in pattern.finditer(body):
        mode = int(match.group(1))
        cap = int(match.group(2)) if match.group(2) is not None else None
        prev = handled.get(mode)
        if mode not in handled:
            handled[mode] = cap
        elif prev is not None:
            handled[mode] = None if cap is None else max(prev, cap)
    return handled


# ===========================================================================
# 1. CPU contract tests: decode parallelism & CUDA merge_mode completeness
# ===========================================================================


def test_select_decode_nc_prime_splits() -> None:
    """Prime/odd split counts must choose wave-balanced nc and never collapse to 1."""
    from invariant_kernel.kernels.common.fa4.phase_host import select_decode_nc

    prime_and_odd_splits = (17, 19, 33, 65, 71, 129, 131, 257)
    smooth_splits = (2, 4, 8, 16, 32, 64, 128, 256)
    batches = (1, 2, 4, 8, 16, 24, 32)

    for sm_count in (148, 132):
        for batch in batches:
            for splits in (*prime_and_odd_splits, *smooth_splits):
                nc_cap = min(splits, max(1, sm_count // (batch * 2)))
                nc = select_decode_nc(batch, splits, sm_count)
                assert 1 <= nc <= nc_cap, (
                    f"nc={nc} out of [1, {nc_cap}] for B={batch}, splits={splits}, sm={sm_count}"
                )
                if nc_cap >= 2:
                    assert nc >= 2, (
                        f"select_decode_nc collapsed to nc=1 (nc_cap={nc_cap}) for "
                        f"B={batch}, splits={splits}, sm={sm_count}"
                    )
                min_iters = (splits + nc_cap - 1) // nc_cap
                expected_nc = (splits + min_iters - 1) // min_iters
                actual_iters = (splits + nc - 1) // nc
                if batch == 1 and splits >= 256:
                    # Allow either pure wave-balanced nc or the explicit B=1 cap=64 rule.
                    assert nc >= min(64, expected_nc), (
                        f"B=1 long-context nc={nc} too small (expected >= {min(64, expected_nc)}) "
                        f"for splits={splits}, sm={sm_count}"
                    )
                    assert actual_iters <= min_iters + 1
                else:
                    assert actual_iters == min_iters, (
                        f"non-optimal waves: B={batch}, splits={splits}, sm={sm_count} gave "
                        f"nc={nc} ({actual_iters} waves vs optimal {min_iters} waves at nc={expected_nc})"
                    )
                    assert nc == expected_nc, (
                        f"expected wave-balanced minimal CTA count nc={expected_nc}, got {nc} "
                        f"for B={batch}, splits={splits}, sm={sm_count}"
                    )


def test_gemma4_decode_merge_modes_implemented_in_cuda() -> None:
    """Every merge_mode emitted by Gemma 4 select_sm100_decode_plan must exist in decode.cu."""
    from invariant_kernel.kernels.gemma4.attention.fa4.decode_sm100 import (
        select_sm100_decode_plan,
    )

    cu_path = REPO_ROOT / "src/invariant_kernel/kernels/gemma4/attention/fa4/decode.cu"
    handled = _parse_cuda_merge_modes(cu_path, "launch_phase_merge_fast")
    assert len(handled) >= 10, f"expected >= 10 merge modes in {cu_path}, found {handled}"

    batches = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    splits_grid = (1, 2, 3, 4, 5, 8, 15, 16, 17, 19, 31, 32, 33, 64, 65, 71, 128, 129, 131, 256, 257, 512)
    missing: list[str] = []
    for batch in batches:
        for splits in splits_grid:
            plan = select_sm100_decode_plan(batch, splits * 512, splits, sm_count=148)
            variant, merge_mode = plan[0], plan[6]
            if variant != 3:
                continue
            if merge_mode not in handled:
                missing.append(f"B={batch},splits={splits} -> mode={merge_mode} (not in decode.cu)")
            else:
                cap = handled[merge_mode]
                if cap is not None and splits > cap:
                    missing.append(
                        f"B={batch},splits={splits} -> mode={merge_mode} exceeds CUDA guard splits<={cap}"
                    )
    assert not missing, "Unhandled Gemma 4 decode merge_mode(s):\n  " + "\n  ".join(missing)


def test_qwen35_decode_merge_modes_implemented_in_cuda() -> None:
    """Every merge_mode emitted by Qwen3.5 select_sm100_decode_plan must exist in decode.cu."""
    from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import (
        select_sm100_decode_plan,
    )

    cu_path = REPO_ROOT / "src/invariant_kernel/kernels/qwen35/fa4/decode.cu"
    handled = _parse_cuda_merge_modes(cu_path, "dispatch_phase_merge_fast")
    assert len(handled) >= 10, f"expected >= 10 merge modes in {cu_path}, found {handled}"

    batches = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    splits_grid = (1, 2, 3, 4, 5, 8, 15, 16, 17, 19, 31, 32, 33, 64, 65, 71, 128, 129, 131, 256, 257, 512)
    missing: list[str] = []
    for batch in batches:
        for splits in splits_grid:
            plan = select_sm100_decode_plan(batch, splits * 512, splits, sm_count=148)
            variant, merge_mode = plan[0], plan[8]
            if variant != 3:
                continue
            if merge_mode not in handled:
                missing.append(f"B={batch},splits={splits} -> mode={merge_mode} (not in decode.cu)")
            else:
                cap = handled[merge_mode]
                if cap is not None and splits > cap:
                    missing.append(
                        f"B={batch},splits={splits} -> mode={merge_mode} exceeds CUDA guard splits<={cap}"
                    )
    assert not missing, "Unhandled Qwen3.5 decode merge_mode(s):\n  " + "\n  ".join(missing)


# ===========================================================================
# 2. CPU unit tests: tools/kernel_benchmark --canary-plus1 helper & CLI
# ===========================================================================


@pytest.mark.tools
def test_canary_plus1_pairs_cover_required_prefill_and_decode_shapes() -> None:
    assert campaign.CANARY_PLUS1_THRESHOLD == pytest.approx(1.25)
    assert campaign.CANARY_PLUS1_PREFILL_PAIRS == ((1024, 1025), (8192, 8193), (16384, 16385))
    assert ((8, 8192), (8, 8193)) in campaign.CANARY_PLUS1_DECODE_PAIRS
    assert ((2, 35840), (2, 35841)) in campaign.CANARY_PLUS1_DECODE_PAIRS

    q35_attn = campaign.canary_plus1_pairs({"name": "qwen35_attention", "family": "attention", "model": "qwen35"})
    prefill_pairs = {(p["base"]["length"], p["plus1"]["length"]) for p in q35_attn if p["phase"] == "prefill"}
    decode_pairs = {
        ((p["base"]["concurrency"], p["base"]["kv_length"]), (p["plus1"]["concurrency"], p["plus1"]["kv_length"]))
        for p in q35_attn
        if p["phase"] == "decode"
    }
    assert prefill_pairs == {(1024, 1025), (8192, 8193), (16384, 16385)}
    assert ((8, 8192), (8, 8193)) in decode_pairs
    assert ((2, 35840), (2, 35841)) in decode_pairs

    g4_attn = campaign.canary_plus1_pairs({"name": "gemma4_attention", "family": "attention", "model": "gemma4"})
    assert {p["mode"] for p in g4_attn if p["phase"] == "prefill"} == {"F_inference", "B"}
    assert len([p for p in g4_attn if p["phase"] == "decode"]) == len(campaign.CANARY_PLUS1_DECODE_PAIRS)

    rms_pairs = campaign.canary_plus1_pairs({"name": "qwen35_rms_norm", "family": "rms_norm", "model": "qwen35"})
    assert all(p["phase"] == "prefill" for p in rms_pairs)
    assert {(p["base"]["length"], p["plus1"]["length"]) for p in rms_pairs} == {
        (1024, 1025), (8192, 8193), (16384, 16385),
    }

    ink_rms_pairs = campaign.canary_plus1_pairs({"name": "inkling2_rms_norm", "family": "rms_norm", "model": "inkling2"})
    assert all(p["phase"] == "prefill" for p in ink_rms_pairs)
    assert {(p["base"]["length"], p["plus1"]["length"]) for p in ink_rms_pairs} == {
        (1024, 1025), (8192, 8193), (16384, 16385),
    }


def test_inkling2_decode_splits_prime_and_plus1_wave_balanced() -> None:
    """Inkling-2 Split-KV planner chooses wave-balanced nc on prime/odd/+1 split counts."""
    from invariant_kernel.kernels.inkling2.attention import select_inkling2_decode_splits

    prime_and_odd_splits = (1, 2, 3, 5, 17, 19, 33, 65, 71, 129, 131, 257, 513)
    smooth_splits = (4, 8, 16, 32, 64, 128, 256)
    cpu = torch.device("cpu")

    for sm_count in (148, 132):
        for num_kv_heads in (1, 8):  # TP=8 (1 KV) and TP=1 (8 KV)
            for batch in (1, 2, 4, 8, 16, 24, 32, 64):
                for max_slots in (*prime_and_odd_splits, *smooth_splits):
                    nc = select_inkling2_decode_splits(
                        batch, num_kv_heads, max_slots, device=cpu, sm_count=sm_count,
                    )
                    work = batch * num_kv_heads
                    if max_slots <= 1 or work >= sm_count:
                        assert nc == 1
                        continue
                    nc_cap = min(max_slots, max(1, sm_count // work))
                    assert 1 <= nc <= nc_cap
                    if nc_cap >= 2:
                        assert nc >= 2, (
                            f"Inkling-2 decode splits collapsed to nc=1 (nc_cap={nc_cap}) for "
                            f"B={batch}, Hkv={num_kv_heads}, slots={max_slots}, sm={sm_count}"
                        )
                    min_iters = (max_slots + nc_cap - 1) // nc_cap
                    expected_nc = (max_slots + min_iters - 1) // min_iters
                    actual_iters = (max_slots + nc - 1) // nc
                    assert actual_iters == min_iters
                    assert nc == expected_nc


def test_inkling2_plus1_eligibility_router_linear_sconv_attnres_moe_vit_cpu() -> None:
    """CPU structural +1 / non-128 / prime eligibility contracts across all Inkling-2 kernel families."""
    import ast
    import inspect

    from invariant_kernel.kernels.common.moe.triton_sort import gemma4_fwd_padded_starts_kernel
    from invariant_kernel.kernels.inkling2 import attn_res, moe, router, sconv, vision

    # 1. Router & unpadded LM-head V=200,058 stay eligible for SM100 CuTe Lean GEMM (no Triton fallback).
    assert router._resolve_sm100_lean_n_pad(384, 4608) == 384
    assert router._resolve_sm100_lean_n_pad(200_058, 4608) == 200_060
    assert router._resolve_sm100_lean_n_pad(201_024, 4608) == 201_024
    assert router._resolve_sm100_lean_n_pad(25_128, 4608) == 25_128

    # 2. Dense BF16 linear (including N=48 sink_proj and N=1640 TP8 qkvr) stays eligible for DeepGEMM NT.
    for n, k, want in (
        (48, 4608, 64),
        (1640, 4608, 1664),
        (6144, 4608, 6144),
        (1024, 4608, 1024),
        (4608, 6144, 4608),
    ):
        assert router._resolve_bf16_linear_n_pad(n, k) == want, (n, k)

    # 3. Dynamic ShortConv tap-projection spec is strictly M-invariant across +1 / prime / large lengths.
    for k in (4608, 1024, 512, 128, 64):
        specs = {
            sconv._select_dynamic_tap_proj_spec(m, k)
            for m in (1, 7, 17, 32, 33, 65, 128, 129, 193, 513, 1025, 8193, 16385, 35818)
        }
        assert len(specs) == 1, f"Dynamic ShortConv tap-proj spec varied across M at K={k}: {specs}"

    # 4. Block AttnRes places dynamic num_tokens on gridDim.x (never gridDim.y) for T >= 65536 / +1 lengths.
    ar_src = inspect.getsource(attn_res._launch_attn_res_fwd)
    assert "_inkling2_attn_res_fwd_kernel[(num_tokens, num_q)]" in ar_src
    assert "_inkling2_attn_res_fwd_kernel[(num_q, num_tokens)]" not in ar_src

    # 5. MoE geometries expose non-pow2 expert counts (384 full, 48 EP8 local) with E_ACTUAL sort masking.
    assert moe.INKLING2_SM100_MOE.local_experts == 384
    assert moe.INKLING2_LOCAL_SM100_MOE.local_experts == 48
    assert moe.INKLING2_SM100_MOE.top_k == 8 and moe.INKLING2_LOCAL_SM100_MOE.top_k == 8
    assert moe.INKLING2_SM100_MOE.quack_cutoff > 0 and moe.INKLING2_LOCAL_SM100_MOE.quack_cutoff > 0
    sort_tree = ast.parse(inspect.getsource(gemma4_fwd_padded_starts_kernel.fn))
    sort_fn = next(n for n in sort_tree.body if isinstance(n, ast.FunctionDef))
    assert "E_ACTUAL" in [a.arg for a in sort_fn.args.args], "non-pow2 E_ACTUAL masking missing from sort kernel"

    # 6. Frozen ViT handles arbitrary prime / non-pow2 multi-image grids with 0-ULP single-vs-packed parity.
    gen = torch.Generator(device="cpu").manual_seed(2026)
    prime_grids = [(1, 1, 1), (1, 3, 5), (1, 5, 7)]
    raw_imgs = [
        torch.randint(-1, 256, (gh * gw, 40, 40, 3), generator=gen, dtype=torch.int32).to(torch.bfloat16)
        for _, gh, gw in prime_grids
    ]
    packed_px = torch.cat(raw_imgs, dim=0)
    meta_packed = vision.build_inkling2_vit_metadata(prime_grids, device=torch.device("cpu"))
    assert meta_packed.num_patches == sum(gh * gw * 4 for _, gh, gw in prime_grids)
    assert meta_packed.num_image_tokens == sum(gh * gw for _, gh, gw in prime_grids)
    cos_p, sin_p = vision.compute_inkling2_vit_rope_cos_sin(prime_grids, device=torch.device("cpu"))
    patches_p = vision.extract_inkling2_patches(packed_px, pixels_are_raw=True)
    off_p = 0
    off_t = 0
    for img, grid in zip(raw_imgs, prime_grids, strict=True):
        cos_s, sin_s = vision.compute_inkling2_vit_rope_cos_sin([grid], device=torch.device("cpu"))
        patches_s = vision.extract_inkling2_patches(img, pixels_are_raw=True)
        n_p = patches_s.shape[0]
        n_t = cos_s.shape[0]
        assert n_t == n_p + 1  # 1 CLS token + gh*gw*4 patches
        assert _diff_bits(patches_p[off_p : off_p + n_p], patches_s) == 0
        assert _diff_bits(cos_p[off_t : off_t + n_t], cos_s) == 0
        assert _diff_bits(sin_p[off_t : off_t + n_t], sin_s) == 0
        off_p += n_p
        off_t += n_t


@pytest.mark.tools
def test_canary_plus1_cli_and_dir_isolation() -> None:
    camp_dir = BENCH_DIR / "campaigns"
    parsed = build_parser().parse_args([
        "campaign", "--config", str(camp_dir / "qwen35.toml"),
        "--canary-plus1", "--canary-threshold", "1.20", "--dry-run",
    ])
    assert parsed.canary_plus1 is True
    assert parsed.canary_threshold == pytest.approx(1.20)
    assert parsed.dry_run is True

    probe_parsed = build_parser().parse_args([
        "canary-plus1-probe", "--spec", "/tmp/spec.json", "--output", "/tmp/out.json",
    ])
    assert probe_parsed.command == "canary-plus1-probe"
    assert probe_parsed.spec == "/tmp/spec.json"

    for name in ("gemma4.toml", "qwen35.toml", "qwen38.toml", "inkling2.toml"):
        cfg_full = campaign.load_config(camp_dir / name)
        cfg_fast = campaign.load_config(camp_dir / name, tier="fast")
        cfg_c = campaign.load_config(camp_dir / name, canary_plus1=True)
        for key in ("runs_dir", "manifests_dir", "artifact_dir", "results_dir", "log_dir"):
            assert cfg_c["campaign"][key].endswith("_canary_plus1"), (name, key)
            assert cfg_c["campaign"][key] != cfg_full["campaign"][key]
            assert cfg_c["campaign"][key] != cfg_fast["campaign"][key]
        for fam_c, fam_full, fam_fast in zip(cfg_c["families"], cfg_full["families"], cfg_fast["families"], strict=True):
            for key in ("runs_dir", "manifests_dir", "results_dir"):
                assert "_canary_plus1" in fam_c[key], (name, fam_c["name"], key)
                assert fam_c[key] != fam_full[key]
                assert fam_c[key] != fam_fast[key]


@pytest.mark.tools
def test_canary_plus1_threshold_evaluation_passes_and_catches_cliffs() -> None:
    pairs = campaign.canary_plus1_pairs({"name": "qwen35_attention", "family": "attention", "model": "qwen35"})
    ok_meas = {p["pair_id"]: {"base_ms": 1.0, "plus1_ms": 1.25} for p in pairs}
    verdict_ok = campaign.evaluate_canary_plus1(pairs, ok_meas, threshold=1.25)
    assert verdict_ok["passed"] is True
    assert verdict_ok["failed_pairs"] == 0
    assert verdict_ok["passed_pairs"] == len(pairs)
    assert verdict_ok["max_ratio"] == pytest.approx(1.25)

    # Simulate an 8x prime-split decode cliff at (B=8, KV=8193) and a mild 1.26x prefill cliff.
    cliff_meas = dict(ok_meas)
    dec_id = next(p["pair_id"] for p in pairs if "decode-b8-kv8192_vs_8193" in p["pair_id"])
    cliff_meas[dec_id] = {"base_ms": 0.25, "plus1_ms": 2.0}
    verdict_cliff = campaign.evaluate_canary_plus1(pairs, cliff_meas, threshold=1.25)
    assert verdict_cliff["passed"] is False
    assert verdict_cliff["failed_pairs"] == 1
    assert verdict_cliff["max_ratio"] == pytest.approx(8.0)
    bad_row = next(r for r in verdict_cliff["results"] if r["pair_id"] == dec_id)
    assert bad_row["ok"] is False and "exceeds 1.2500" in bad_row["reason"]

    # Missing, NaN, zero, and error measurements all fail closed.
    broken = dict(ok_meas)
    broken.pop(pairs[0]["pair_id"])
    broken[pairs[1]["pair_id"]] = {"base_ms": 0.0, "plus1_ms": 1.0}
    broken[pairs[2]["pair_id"]] = {"base_ms": float("nan"), "plus1_ms": 1.0}
    broken[pairs[3]["pair_id"]] = {"error": "RuntimeError: simulated failure"}
    verdict_bad = campaign.evaluate_canary_plus1(pairs, broken, threshold=1.25)
    assert verdict_bad["passed"] is False
    assert verdict_bad["failed_pairs"] == 4

    for bad_thr in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(campaign.CampaignError):
            campaign.evaluate_canary_plus1(pairs, ok_meas, threshold=bad_thr)


@pytest.mark.tools
def test_canary_plus1_runs_dir_evaluation_and_report_rendering(tmp_path: Path) -> None:
    fam = {"name": "qwen35_rms_norm", "family": "rms_norm", "model": "qwen35", "modes": ["F_inference"]}
    pairs = campaign.canary_plus1_pairs(fam)
    assert len(pairs) == 3

    # (a) Standard kbench report.json + manifest.json directories
    runs_a = tmp_path / "runs_manifest_style"
    for p in pairs:
        for tag, spec, ms in (("base", p["base"], 0.100), ("plus1", p["plus1"], 0.105)):
            cell_dir = runs_a / f"{p['pair_id']}-{tag}"
            write_json(cell_dir / "manifest.json", {
                "case": {
                    "phase": p["phase"], "mode": p["mode"], "instance": p["instance"],
                    "length": spec["length"], "concurrency": spec["concurrency"],
                    "kv_length": spec["kv_length"],
                },
            })
            write_json(cell_dir / "report.json", {
                "status": "diagnostic_complete",
                "ratio": {"candidate_process_medians_ms": [ms, ms * 1.01, ms * 0.99]},
            })
    verdict_a = campaign.evaluate_canary_plus1_runs(fam, runs_a, threshold=1.25)
    assert verdict_a["passed"] is True
    assert verdict_a["passed_pairs"] == 3
    md = campaign.render_canary_plus1_report(fam["name"], verdict_a)
    assert "Plus-1 Cliff Canary Report: qwen35_rms_norm" in md
    assert "**PASS**" in md and "L=1024" in md and "L=1025" in md

    # (b) Probe JSON receipt with a cliff failure
    runs_b = tmp_path / "runs_probe_style"
    meas = {p["pair_id"]: {"base_ms": 0.1, "plus1_ms": 0.102} for p in pairs}
    meas[pairs[-1]["pair_id"]] = {"base_ms": 0.1, "plus1_ms": 0.15}
    write_json(runs_b / "canary_plus1_report.json", {"measurements": meas})
    verdict_b = campaign.evaluate_canary_plus1_runs(fam, runs_b, threshold=1.25)
    assert verdict_b["passed"] is False and verdict_b["failed_pairs"] == 1
    assert "**FAIL**" in campaign.render_canary_plus1_report(fam["name"], verdict_b)


@pytest.mark.tools
def test_canary_plus1_campaign_dry_run_and_fake_host_execution(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    toml_path = tmp_path / "mini.toml"
    toml_path.write_text(
        f'[campaign]\nname = "mini"\nruns_dir = "{sandbox}/runs"\n'
        f'manifests_dir = "{sandbox}/manifests"\nartifact_dir = "{sandbox}/artifacts"\n'
        f'results_dir = "{sandbox}/results"\nlog_dir = "{sandbox}/logs"\n\n'
        f'[env.test]\npython = "{sys.executable}"\nimports = ["math"]\n\n'
        f'[[family]]\nname = "qwen35_rms_norm"\nfamily = "rms_norm"\nmodel = "qwen35"\n'
        f'candidate_env = "test"\nbaseline = "liger_rms"\nmodes = ["F_inference"]\n'
    )

    # 1. Dry-run writes nothing to disk and returns 0.
    lines: list[str] = []
    a_dry = dry_run_args(toml_path)
    a_dry.canary_plus1 = True
    a_dry.canary_threshold = 1.25
    assert campaign.campaign_main(a_dry, host=dry_run_host(), stdout=lines.append) == 0
    assert not sandbox.exists()
    assert any("1024 -> L=1025" in line for line in lines)
    assert any("runs_canary_plus1" in line for line in lines)

    # 2. Fake GPU execution: PASS then FAIL on cliff.
    def _run_with_ratio(plus1_ratio: float) -> int:
        executed: list[list[str]] = []

        def fake_execute(cmd, out_log, timeout, env=None):
            executed.append(cmd)
            spec_idx = cmd.index("--spec") + 1
            out_idx = cmd.index("--output") + 1
            spec = json.loads(Path(cmd[spec_idx]).read_text())
            meas = {p["pair_id"]: {"base_ms": 0.2, "plus1_ms": 0.2 * plus1_ratio} for p in spec["pairs"]}
            verdict = campaign.evaluate_canary_plus1(spec["pairs"], meas, threshold=spec["threshold"])
            verdict["run_id"] = spec["run_id"]
            verdict["measurements"] = meas
            write_json(cmd[out_idx], verdict)
            return {"returncode": 0 if verdict["passed"] else 1, "timed_out": False}

        host = campaign.Host(
            execute=fake_execute,
            smi=lambda: {1: []},
            run_command=lambda cmd, env=None, timeout=900: (0, ""),
            revision=lambda _repo: "deadbeef",
            environ={},
        )
        args = SimpleNamespace(
            config=str(toml_path), family=None, gpus="1", dry_run=False, controls_only=False,
            report_only=False, report_output=None, accept_pin_changes=False, tier=None,
            runs_dir=None, manifests_dir=None, results_dir=None,
            canary_plus1=True, canary_threshold=1.25,
        )
        code = campaign.campaign_main(args, host=host, stdout=lambda _m: None)
        assert len(executed) == 1 and "canary-plus1-probe" in executed[0]
        return code

    assert _run_with_ratio(1.05) == 0
    md_pass = (sandbox / "results_canary_plus1/canary_plus1_report.md").read_text()
    assert "**PASS**" in md_pass
    assert not (sandbox / "runs").exists()

    # Report-only mode reads isolated results without touching GPUs.
    rep_args = SimpleNamespace(
        config=str(toml_path), family=None, gpus=None, dry_run=False, controls_only=False,
        report_only=True, report_output=str(tmp_path / "custom.md"), accept_pin_changes=False,
        tier=None, runs_dir=None, manifests_dir=None, results_dir=None,
        canary_plus1=True, canary_threshold=1.25,
    )
    assert campaign.campaign_main(rep_args, host=dry_run_host(), stdout=lambda _m: None) == 0
    assert "**PASS**" in (tmp_path / "custom.md").read_text()

    assert _run_with_ratio(2.50) == 1
    md_fail = (sandbox / "results_canary_plus1/canary_plus1_report.md").read_text()
    assert "**FAIL**" in md_fail


@pytest.mark.tools
def test_canary_plus1_all_30_production_families_have_builders_and_dry_run_checks_envs(
    tmp_path: Path, monkeypatch
) -> None:
    """Lock all enabled families across discovered campaigns/*.toml and enforce P1-2 --dry-run checks."""
    camp_dir = BENCH_DIR / "campaigns"
    campaign_tomls = sorted(camp_dir.glob("*.toml"))
    assert len(campaign_tomls) >= 3
    total_fams = 0
    total_pairs = 0

    for toml_path in campaign_tomls:
        toml_name = toml_path.name
        cfg = campaign.load_config(toml_path, canary_plus1=True)
        if not any(f.get("enabled", True) for f in cfg.get("families", ())):
            continue
        fams = campaign.pick_families(cfg)
        assert len(fams) > 0, toml_name
        assert len({f["name"] for f in fams}) == len(fams), toml_name
        total_fams += len(fams)
        for fam in fams:
            pairs = campaign.canary_plus1_pairs(fam)
            assert len(pairs) >= 3, (toml_name, fam["name"])
            campaign.validate_canary_plus1_pairs(fam, pairs)
            assert all(campaign.has_canary_builder(p) for p in pairs), (toml_name, fam["name"])
            total_pairs += len(pairs)

        # Rewrite env python paths to sys.executable in a sandbox TOML and verify --canary-plus1 --dry-run runs check_envs.
        raw_text = toml_path.read_text()
        sandbox_out = tmp_path / f"sb_{toml_name}"
        for slug in ("gemma4", "qwen35", "qwen38", "qwen4_35b", "glm5", "inkling2"):
            raw_text = raw_text.replace(f"${{KBENCH_ROOT}}/{slug}", str(sandbox_out))
        for env_py in (
            "${KBENCH_ROOT}/golden/bin/python",
            "${KBENCH_ROOT}/liger/bin/python",
            "${KBENCH_ROOT}/deepgemm/bin/python",
            "${KBENCH_ROOT}/fla/bin/python",
            "${KBENCH_ROOT}/flashqla/bin/python",
            "${KBENCH_ROOT}/flashinfer/bin/python",
            "${KBENCH_ROOT}/sonicmoe/bin/python",
            "${KBENCH_ROOT}/rl_v32/bin/python",
            "${KBENCH_ROOT}/vllm/bin/python",
        ):
            raw_text = raw_text.replace(env_py, str(Path(sys.executable).resolve()))
        sb_toml = tmp_path / f"canary_{toml_name}"
        sb_toml.write_text(raw_text)

        env_checks: list[int] = []
        host_ok = campaign.Host(
            execute=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("dry_run must not execute")),
            smi=lambda: {0: []},
            run_command=lambda *_a, **_kw: (env_checks.append(1) or (0, "")),
            revision=lambda _repo: "deadbeef",
        )
        args_ok = dry_run_args(sb_toml, canary_plus1=True, canary_threshold=1.25)
        assert campaign.campaign_main(args_ok, host=host_ok, stdout=lambda _m: None) == 0
        assert len(env_checks) == 0, f"{toml_name}: --canary-plus1 --dry-run must stay pure-CPU without check_envs"
        assert not sandbox_out.exists()

        # P1-2: failing check_envs on live (non-dry-run) execution must fail closed before touching GPUs.
        host_bad_env = campaign.Host(
            execute=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must fail closed before execute")),
            smi=lambda: {0: []},
            run_command=lambda *_a, **_kw: (1, "ImportError: simulated missing package"),
            revision=lambda _repo: "deadbeef",
        )
        args_live = dry_run_args(sb_toml, dry_run=False, canary_plus1=True, canary_threshold=1.25)
        with pytest.raises(campaign.CampaignError, match="environment check failed"):
            campaign.campaign_main(args_live, host=host_bad_env, stdout=lambda _m: None)

    assert total_fams > 0
    assert total_pairs >= total_fams * 3

    # P1-2: missing builder must fail --canary-plus1 --dry-run closed before touching GPUs.
    sb_q38 = tmp_path / "canary_qwen38.toml"
    monkeypatch.setattr(campaign, "has_canary_builder", lambda _pair: False)
    with pytest.raises(campaign.CampaignError, match="missing \\+1 canary builder"):
        campaign.campaign_main(
            dry_run_args(sb_q38, canary_plus1=True, canary_threshold=1.25),
            host=dry_run_host(),
            stdout=lambda _m: None,
        )


@pytest.mark.tools
def test_canary_plus1_p0_1_gemma4_swa_decode_abi_and_p1_1_backward_mode_contracts(monkeypatch) -> None:
    """Verify P0-1 (Gemma4 SWA page16 keyword ABI) and P1-1 (linear/moe B and F+B backward callables)."""
    import types as _types
    from invariant_kernel.integrations.transformers import controlled_linear as cl_mod
    from invariant_kernel.kernels.gemma4.swa import triton as swa_triton_mod
    from invariant_kernel.kernels.qwen35 import linear as q35_lin_mod

    # 1. P0-1: Gemma 4 SWA decode canary uses page_size=16 and keyword-only workspace + paged_forward ABIs.
    recorded_ws: list[tuple[tuple, dict]] = []
    recorded_fwd: list[tuple[tuple, dict]] = []

    def spy_alloc_ws(*args, **kwargs):
        recorded_ws.append((args, kwargs))
        return _types.SimpleNamespace(tag="ws_ok")

    def spy_paged_fwd(*args, **kwargs):
        recorded_fwd.append((args, kwargs))
        return args[0]

    monkeypatch.setattr(swa_triton_mod, "allocate_gemma4_swa_workspace", spy_alloc_ws)
    monkeypatch.setattr(swa_triton_mod, "gemma4_swa_paged_forward", spy_paged_fwd)

    swa_pair = {
        "family": "sliding_attention", "model": "gemma4",
        "phase": "decode", "mode": "F_inference", "instance": "rollout",
    }
    fn_swa = campaign._build_canary_callable(
        torch, swa_pair, {"length": 1, "concurrency": 8, "kv_length": 8193}, torch.device("cpu"),
    )
    fn_swa()
    assert len(recorded_ws) == 1 and recorded_ws[0][0] == ()
    assert recorded_ws[0][1] == {
        "num_query_tokens": 8, "max_query_len": 1, "max_seq_len": 8193, "device": torch.device("cpu"),
    }
    assert len(recorded_fwd) == 1
    fwd_pos, fwd_kw = recorded_fwd[0]
    assert len(fwd_pos) == 3  # (q, k, v) positional; metadata is keyword-only
    q_t, k_t, _v_t = fwd_pos
    assert tuple(q_t.shape) == (8, 16, 256)
    assert tuple(k_t.shape) == (8 * ((8193 + 15) // 16), 16, 8, 256)  # page_size == 16, ceiling pages == 513
    assert set(fwd_kw) == {"query_start_loc", "seq_lens", "block_table", "max_query_len", "max_seq_len", "workspace"}
    assert tuple(fwd_kw["block_table"].shape) == (8, 513)
    assert fwd_kw["max_query_len"] == 1 and fwd_kw["max_seq_len"] == 8193

    # 2. P1-1: Linear F_inference vs B vs F+B build distinct forward / backward / F+B callables on CPU.
    lin_events: list[str] = []

    def fake_q35_fwd(x, w):
        lin_events.append("fwd")
        return F.linear(x, w)

    orig_cl_bwd = cl_mod.ControlledLinear.backward

    class SpyControlledLinear:
        @staticmethod
        def forward(ctx, hidden_states, weight, forward, allow_cpu_reference):
            shape = hidden_states.shape
            flat = hidden_states.reshape(-1, shape[-1]).contiguous()
            ctx.save_for_backward(flat, weight)
            ctx.input_shape = shape
            out = forward(flat, weight.to(dtype=flat.dtype).contiguous())
            return out.view(*shape[:-1], out.shape[-1])

        @staticmethod
        def backward(ctx, grad_output):
            lin_events.append("bwd")
            return orig_cl_bwd(ctx, grad_output)

    monkeypatch.setattr(q35_lin_mod, "qwen35_bf16_linear_forward", fake_q35_fwd)
    monkeypatch.setattr(cl_mod, "ControlledLinear", SpyControlledLinear)
    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        _types.SimpleNamespace(__name__="deep_gemm", __file__=__file__, __version__="2.6.1"),
    )
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *_a, **_k: self)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: None)

    for mode, inst, want in (
        ("F_inference", "n12352k2048", ["fwd"]),
        ("B", "n8192k2048", ["bwd"]),
        ("F+B", "n8192k2048", ["fwd", "bwd"]),
    ):
        fn_lin = campaign._build_canary_callable(
            torch,
            {"family": "linear", "model": "qwen35", "phase": "prefill", "mode": mode, "instance": inst},
            {"length": 17, "concurrency": 1, "kv_length": None},
            torch.device("cpu"),
        )
        lin_events.clear()
        fn_lin()
        assert lin_events == want, (mode, lin_events, want)

    # 3. Regression guards from Wave 5 Review:
    #    - qwen38_qsa uses 6 TP4-local Q heads (never 24) on both decode and prefill;
    #    - gemma4_attention uses GEMMA4_FULL_ATTENTION_REGION_SIZE (512, never 256).
    from invariant_kernel.attention_config import GEMMA4_FULL_ATTENTION_REGION_SIZE
    from invariant_kernel.kernels.gemma4.attention.fa4 import runtime as gemma4_fa4_rt
    from invariant_kernel.kernels.qwen38.qsa import qsa as qwen38_qsa_mod

    qsa_shapes: list[tuple[int, ...]] = []

    def spy_qsa_attn(q, k_cache, v_cache, *args, **kwargs):
        qsa_shapes.append(tuple(q.shape))
        return torch.zeros_like(q)

    monkeypatch.setattr(qwen38_qsa_mod, "qwen38_qsa_fixed_sparse_paged_attention", spy_qsa_attn)
    fn_qsa_dec = campaign._build_canary_callable(
        torch,
        {"family": "qsa", "model": "qwen38", "phase": "decode", "mode": "F_inference", "instance": "rollout"},
        {"length": 1, "concurrency": 2, "kv_length": 193},
        torch.device("cpu"),
    )
    fn_qsa_pref = campaign._build_canary_callable(
        torch,
        {"family": "qsa", "model": "qwen38", "phase": "prefill", "mode": "F_inference", "instance": "rollout"},
        {"length": 193, "concurrency": 1, "kv_length": None},
        torch.device("cpu"),
    )
    fn_qsa_dec()
    fn_qsa_pref()
    assert qsa_shapes == [(2, 6, 256), (193, 6, 256)], qsa_shapes

    fa4_configs: list[tuple[int, int]] = []

    class SpyGemma4Attention:
        def __init__(self, q, k, v, *, output=None, config=None, **_kw):
            fa4_configs.append((int(config.region_size), int(config.tile_n)))
            self._out = output

        def run(self):
            return self._out

    monkeypatch.setattr(gemma4_fa4_rt, "Attention", SpyGemma4Attention)
    for g_phase, g_shape in (
        ("decode", {"length": 1, "concurrency": 4, "kv_length": 193}),
        ("prefill", {"length": 193, "concurrency": 1, "kv_length": None}),
    ):
        campaign._build_canary_callable(
            torch,
            {"family": "attention", "model": "gemma4", "phase": g_phase, "mode": "F_inference", "instance": "rollout"},
            g_shape,
            torch.device("cpu"),
        )
    assert fa4_configs == [
        (GEMMA4_FULL_ATTENTION_REGION_SIZE, 32),
        (GEMMA4_FULL_ATTENTION_REGION_SIZE, 32),
    ], fa4_configs


# ===========================================================================
# 3. GPU +1 route-assertion & parity tests (Qwen3.5 + Gemma 4 on SM100)
# ===========================================================================


def _make_qwen35_paged_kv(
    k_contig: torch.Tensor,
    v_contig: torch.Tensor,
    *,
    page_size: int = 64,
    seed: int = 0,
):
    """Pack [B, K, 2, 256] K/V into randomized NHD pages with NaN tails."""
    device = k_contig.device
    batch, kv_len = k_contig.shape[:2]
    pages_per_req = (kv_len + page_size - 1) // page_size
    phys_cap = pages_per_req * page_size
    total_pages = batch * pages_per_req + 2
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    pt = perm[: batch * pages_per_req].view(batch, pages_per_req).contiguous().to(device)
    kp = torch.full((total_pages, page_size, 2, 256), float("nan"), device=device, dtype=torch.bfloat16)
    # Spare pages hold NaN in both K and V; inside a partially-filled active page, K tail holds NaN
    # (masked before softmax) while V tail holds a large finite sentinel (0.0 * NaN == NaN in MMA).
    vp = torch.full_like(kp, float("nan"))
    for bi in range(batch):
        for p in range(pages_per_req):
            pid = int(pt[bi, p].item())
            start = p * page_size
            cnt = min(page_size, kv_len - start)
            vp[pid].fill_(1234.5)
            kp[pid, :cnt] = k_contig[bi, start : start + cnt]
            vp[pid, :cnt] = v_contig[bi, start : start + cnt]
    uk = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    return kp, vp, pt, uk, phys_cap


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen35_fa4_prefill_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.5 FA4 prefill takes virtual SM100 fast path (0 workspace, no WarpDecode) with 0-ULP parity."""
    from invariant_kernel.kernels.qwen35.fa4 import decode as fa4_decode_mod
    from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(1100 + seq_len)
    q = (torch.randn((1, seq_len, 16, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    k = (torch.randn((1, seq_len, 2, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v = torch.randn((1, seq_len, 2, 256), generator=gen, dtype=torch.float32).bfloat16().to(device)
    g = torch.randn((1, seq_len, 16, 256), generator=gen, dtype=torch.float32).bfloat16().to(device)

    orig_warp = fa4_decode_mod.WarpDecode

    def _forbid_warp(*args, **kwargs):
        raise AssertionError(f"Qwen3.5 FA4 prefill unexpectedly fell back to WarpDecode at N={seq_len}")

    monkeypatch.setattr(fa4_decode_mod, "WarpDecode", _forbid_warp)
    plan = Attention(q, k, v, gate=g, config=Config())
    assert plan.route == "virtual"
    assert plan._sm100_decode is False
    assert plan.workspace_bytes == 0
    out_v, lse_v = plan.run()
    torch.cuda.synchronize()
    assert torch.isfinite(out_v).all() and torch.isfinite(lse_v).all()

    if seq_len <= 1025:
        monkeypatch.setattr(fa4_decode_mod, "WarpDecode", orig_warp)
        oracle = Attention(q, k, v, gate=g, config=Config(), route="decode")
        out_o, lse_o = oracle.run()
        torch.cuda.synchronize()
        assert _diff_bits(out_v, out_o) == 0, f"Qwen3.5 FA4 prefill output mismatch at N={seq_len}"
        assert _diff_bits(lse_v, lse_o) == 0, f"Qwen3.5 FA4 prefill LSE mismatch at N={seq_len}"
    else:
        # 0-ULP prefix invariance on first 513 tokens + 0-ULP P-D match at the final +1 token.
        prefix_out, prefix_lse = Attention(
            q[:, :513].contiguous(), k[:, :513].contiguous(), v[:, :513].contiguous(),
            gate=g[:, :513].contiguous(), config=Config(),
        ).run()
        kp, vp, pt, uk, phys_cap = _make_qwen35_paged_kv(k, v, page_size=64, seed=seq_len)
        dec_plan = Attention(
            q[:, -1:].contiguous(), kp, vp, gate=g[:, -1:].contiguous(),
            page_table=pt, seqused_k=uk, kv_capacity=phys_cap, config=Config(),
        )
        assert dec_plan._sm100_decode is True
        dec_out, dec_lse = dec_plan.run()
        torch.cuda.synchronize()
        assert _diff_bits(out_v[:, :513], prefix_out) == 0
        assert _diff_bits(lse_v[:, :, :513], prefix_lse) == 0
        assert _diff_bits(out_v[:, -1:], dec_out) == 0
        assert _diff_bits(lse_v[:, :, -1:], dec_lse) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "batch,kv_len",
    _tier_cases(
        (
            (1, 193),
            (2, 513),
            (8, 1025),
            (8, 8193),
            (16, 8193),
            (8, 16385),
            (2, 35818),
            (2, 35841),
        ),
        default=((1, 193), (8, 8193)),
    ),
)
def test_qwen35_fa4_decode_plus1_route_and_parity(monkeypatch, batch: int, kv_len: int) -> None:
    """Qwen3.5 FA4 paged decode takes Sm100Decode (never WarpDecode) with 0-ULP parity on +1 KV."""
    from invariant_kernel.kernels.qwen35.fa4 import decode as fa4_decode_mod
    from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import Sm100Decode
    from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(2200 + batch * 97 + kv_len)
    q = (torch.randn((batch, 1, 16, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    g = torch.randn((batch, 1, 16, 256), generator=gen, dtype=torch.float32).bfloat16().to(device)
    k_c = (torch.randn((batch, kv_len, 2, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_c = torch.randn((batch, kv_len, 2, 256), generator=gen, dtype=torch.float32).bfloat16().to(device)
    kp, vp, pt, uk, phys_cap = _make_qwen35_paged_kv(k_c, v_c, page_size=64, seed=batch * 131 + kv_len)
    del k_c, v_c

    def _forbid_warp(*args, **kwargs):
        raise AssertionError(f"Qwen3.5 FA4 decode fell back to WarpDecode at B={batch}, KV={kv_len}")

    monkeypatch.setattr(fa4_decode_mod, "WarpDecode", _forbid_warp)
    dec_plan = Attention(
        q, kp, vp, gate=g, page_table=pt, seqused_k=uk, kv_capacity=phys_cap, config=Config(),
    )
    assert dec_plan.route == "decode"
    assert dec_plan._sm100_decode is True
    assert isinstance(dec_plan.decode, Sm100Decode)
    out_dec, lse_dec = dec_plan.run()

    ref_plan = Attention(
        q, kp, vp, gate=g, page_table=pt, seqused_k=uk, kv_capacity=phys_cap,
        config=Config(), route="virtual",
    )
    out_ref, lse_ref = ref_plan.run()
    torch.cuda.synchronize()
    assert torch.isfinite(out_dec).all() and torch.isfinite(lse_dec).all(), (
        f"non-finite decode output at B={batch}, KV={kv_len}"
    )
    assert _diff_bits(out_dec, out_ref) == 0, f"decode output mismatch at B={batch}, KV={kv_len}"
    assert _diff_bits(lse_dec, lse_ref) == 0, f"decode LSE mismatch at B={batch}, KV={kv_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen35_gdn_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.5 GDN forward & backward take SM100 fast paths across +1 lengths with 0-ULP/Gate-2 parity."""
    from invariant_kernel.kernels.gdn import (
        causal_wy_prefill,
        chunk_synced,
        fla_backward,
        ops as gdn_ops,
        sm100_backward,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(3300 + seq_len)
    q = (torch.randn((1, seq_len, 16, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    k = (torch.randn((1, seq_len, 16, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    v = (torch.randn((1, seq_len, 32, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    a = (torch.randn((1, seq_len, 32), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    b = (torch.randn((1, seq_len, 32), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    A_log = torch.log(torch.empty((32,), dtype=torch.float32).uniform_(1.0, 8.0, generator=gen)).to(device)
    dt_bias = (torch.randn((32,), generator=gen, dtype=torch.float32) * 0.1).to(device)
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

    # Forward route assertion: SM100 Causal-WY prefill is called; Triton pool fallback is NOT.
    orig_causal_wy = causal_wy_prefill.causal_wy_prefill_fwd
    orig_pool_core = gdn_ops.gdn_native_core_kernel
    cute_calls = 0

    def _spy_causal_wy(*args, **kwargs):
        nonlocal cute_calls
        cute_calls += 1
        return orig_causal_wy(*args, **kwargs)

    def _forbid_pool_core(*args, **kwargs):
        raise AssertionError(f"GDN forward unexpectedly fell back to gdn_native_core_kernel at N={seq_len}")

    monkeypatch.setattr(causal_wy_prefill, "causal_wy_prefill_fwd", _spy_causal_wy)
    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", _forbid_pool_core)
    out_bf16 = chunk_synced.gdn_native_chunk_synced_fwd(
        q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu, chunk_size=64,
    )
    assert cute_calls >= 1

    # 0-ULP forward invariance (2D vs 3D a/b, sliced-view causal prefix) + Gate-2 parity vs pool reference.
    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", orig_pool_core)
    out_pool = chunk_synced.gdn_native_chunk_synced_fwd(
        q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu, chunk_size=64, state_mode="pool",
    )
    out_2d = chunk_synced.gdn_native_chunk_synced_fwd(
        q, k, v, a.squeeze(0), b.squeeze(0), A_log, dt_bias, cu_seqlens=cu, chunk_size=64,
    )
    if seq_len > 1:
        sub_len = seq_len - 1
        sub_cu = torch.tensor([0, sub_len], dtype=torch.int32, device=device)
        out_sub_bf16 = chunk_synced.gdn_native_chunk_synced_fwd(
            q[:, :sub_len], k[:, :sub_len], v[:, :sub_len], a[:, :sub_len], b[:, :sub_len],
            A_log, dt_bias, cu_seqlens=sub_cu, chunk_size=64,
        )
        assert _diff_bits(out_sub_bf16, out_bf16[:, :sub_len]) == 0, (
            f"GDN Causal-WY sliced-view prefix mismatch at N={seq_len} (sub={sub_len})"
        )
    torch.cuda.synchronize()
    assert _cosine_f64(out_bf16, out_pool) > 0.9999, f"GDN Causal-WY vs pool Gate-2 mismatch at N={seq_len}"
    assert _diff_bits(out_bf16, out_2d) == 0, f"GDN 2D vs 3D a/b mismatch at N={seq_len}"

    # Backward route assertion: native SM100 CuTe backward is called; external FLA and Triton fallbacks are NOT.
    from invariant_kernel.kernels.gdn import cute_bwd

    do = (torch.randn((1, seq_len, 32, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    orig_sm100_vjp = sm100_backward.sm100_gdn_native_core_vjp
    orig_cute_kkt = cute_bwd.cute_kkt_solve_64_sm100
    orig_cute_h = cute_bwd.cute_recompute_h_sm100
    orig_cute_bwd = cute_bwd.cute_fused_gdr_bwd_sm100
    bwd_calls = 0
    cute_calls = {"kkt": 0, "h": 0, "bwd": 0}

    def _spy_sm100_vjp(*args, **kwargs):
        nonlocal bwd_calls
        bwd_calls += 1
        return orig_sm100_vjp(*args, **kwargs)

    def _spy_cute(key, fn):
        def _wrap(*args, **kwargs):
            cute_calls[key] += 1
            return fn(*args, **kwargs)
        return _wrap

    def _forbid_fla(*args, **kwargs):
        raise AssertionError(f"GDN backward unexpectedly fell back to external FLA at N={seq_len}")

    monkeypatch.setattr(sm100_backward, "sm100_gdn_native_core_vjp", _spy_sm100_vjp)
    monkeypatch.setattr(cute_bwd, "cute_kkt_solve_64_sm100", _spy_cute("kkt", orig_cute_kkt))
    monkeypatch.setattr(cute_bwd, "cute_recompute_h_sm100", _spy_cute("h", orig_cute_h))
    monkeypatch.setattr(cute_bwd, "cute_fused_gdr_bwd_sm100", _spy_cute("bwd", orig_cute_bwd))
    monkeypatch.setattr(fla_backward, "get_fla_chunk_backward", _forbid_fla)
    grads = fla_backward.fla_native_core_vjp(
        q, k, v, a.squeeze(0), b.squeeze(0), A_log, dt_bias, do, None, cu, 64,
    )
    torch.cuda.synchronize()
    assert bwd_calls == 1
    assert cute_calls == {"kkt": 1, "h": 1, "bwd": 1}, f"GDN backward missed CuTe SM100 path at N={seq_len}: {cute_calls}"
    assert len(grads) == 7 and all(torch.isfinite(t).all() for t in grads)

    if seq_len <= 1025:
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a.squeeze(0), b.squeeze(0), A_log, dt_bias)]
        with torch.enable_grad():
            o_ref = gdn_ops._eager_native_composition(*leaves, cu, 64)
            ref_grads = torch.autograd.grad(o_ref, leaves, do.float())
        for name, gr, gc in zip(("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias"), ref_grads, grads, strict=True):
            cos = _cosine_f64(gr.to(gc.dtype), gc)
            assert cos > 0.999, f"GDN backward {name} cosine={cos:.6f} at N={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen35_linear_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.5 dense BF16 linear routes through SM100 dispatcher (not fixed_matmul) with 0-ULP parity."""
    deep_gemm = pytest.importorskip("deep_gemm")
    from invariant_kernel.kernels.qwen35 import linear as q35_linear
    from invariant_kernel.kernels.qwen35 import linear_sm100 as q35_linear_sm100

    device = torch.device("cuda")
    orig_sm100 = q35_linear_sm100.run_qwen35_sm100_linear_into
    sm100_calls = 0

    def _spy_sm100(*args, **kwargs):
        nonlocal sm100_calls
        sm100_calls += 1
        return orig_sm100(*args, **kwargs)

    def _forbid_fixed(*args, **kwargs):
        raise AssertionError(f"Qwen3.5 linear unexpectedly fell back to _fixed_matmul at M={seq_len}")

    monkeypatch.setattr(q35_linear_sm100, "run_qwen35_sm100_linear_into", _spy_sm100)
    monkeypatch.setattr(q35_linear, "_fixed_matmul", _forbid_fixed)

    shapes = ((4096, 2048), (2048, 4096), (512, 2048), (32, 2048))
    gen = torch.Generator(device="cpu").manual_seed(4400 + seq_len)
    for n, k in shapes:
        x = (torch.randn((seq_len, k), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        w = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
        cand = q35_linear.qwen35_bf16_linear_forward(x, w)
        ref = torch.empty_like(cand)
        deep_gemm.bf16_gemm_nt(x, w, ref, compiled_dims="nk")
        torch.cuda.synchronize()
        assert _diff_bits(cand, ref) == 0, f"Qwen3.5 linear 0-ULP mismatch at ({n},{k}), M={seq_len}"
    assert sm100_calls == len(shapes)


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_MOE_CUTOFF_2048_TIERED)
def test_qwen35_moe_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.5 MoE routes calibrated small-M Triton / large-M QuACK SM100 with 0-ULP parity across +1 M."""
    from invariant_kernel.kernels.common.moe import sm100_swiglu as moe_mod

    if not moe_mod._HAS_QUACK_SM100:
        pytest.skip("QuACK SM100 required")

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(5500 + seq_len)
    x = (torch.randn((seq_len, 2048), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    w13 = (torch.randn((256, 1024, 2048), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)
    w2 = (torch.randn((256, 2048, 512), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)
    ids = torch.randint(0, 256, (seq_len, 8), generator=gen, dtype=torch.int32).to(device)
    logits = torch.randn((seq_len, 8), generator=gen, dtype=torch.float32)
    wts = torch.softmax(logits, dim=-1).to(device)

    orig_quack = moe_mod._quack_sm100_forward_impl
    orig_triton = moe_mod._triton_small_m_forward
    quack_calls = 0
    triton_calls = 0

    def _spy_quack(*args, **kwargs):
        nonlocal quack_calls
        quack_calls += 1
        return orig_quack(*args, **kwargs)

    def _spy_triton(*args, **kwargs):
        nonlocal triton_calls
        triton_calls += 1
        return orig_triton(*args, **kwargs)

    monkeypatch.setattr(moe_mod, "_quack_sm100_forward_impl", _spy_quack)
    monkeypatch.setattr(moe_mod, "_triton_small_m_forward", _spy_triton)
    out = moe_mod.sm100_swiglu_moe_forward(x, w13, w2, wts, ids)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    if seq_len < moe_mod.QWEN35_SM100_MOE.quack_cutoff:
        assert triton_calls == 1 and quack_calls == 0
        # Cross-route 0-ULP parity against QuACK SM100.
        out_quack = orig_quack(
            x, w13, w2, wts, ids, moe_mod.QWEN35_SM100_MOE,
            expert_offset=0, out=torch.empty_like(x), return_state=False,
            ep_tree_leaves=0, shared_leaves=None,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out, out_quack) == 0, f"MoE Triton vs QuACK 0-ULP mismatch at M={seq_len}"
    else:
        assert quack_calls == 1 and triton_calls == 0, (
            f"MoE at M={seq_len} (>= {moe_mod.QWEN35_SM100_MOE.quack_cutoff}) must stay on QuACK SM100"
        )
        # 0-ULP slice invariance across head, 16384-chunk boundary, and +1 tail tokens.
        monkeypatch.setattr(moe_mod, "_triton_small_m_forward", orig_triton)
        probe_idx = [0, 1, seq_len - 2, seq_len - 1]
        if seq_len > 16384:
            probe_idx.extend([16383, 16384])
        idx_t = torch.tensor(sorted(set(probe_idx)), device=device, dtype=torch.long)
        out_slice = moe_mod.sm100_swiglu_moe_forward(
            x[idx_t].contiguous(), w13, w2, wts[idx_t].contiguous(), ids[idx_t].contiguous(),
        )
        torch.cuda.synchronize()
        assert _diff_bits(out[idx_t], out_slice) == 0, f"MoE +1 slice invariance mismatch at M={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen35_rms_norm_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.5 RMSNorm (hidden + strided 3D q_norm + backward) keeps SM100 fast path & 0-ULP parity."""
    from invariant_kernel.kernels.common import rms_norm as common_rms
    from invariant_kernel.kernels.qwen35 import norm_rope as q35_norm

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(6600 + seq_len)

    # Track calls into shared SM100 forward to verify zero-copy strided routing.
    orig_fwd = q35_norm.sm100_rms_norm_forward
    recorded_kwargs: list[dict] = []

    def _spy_fwd(*args, **kwargs):
        recorded_kwargs.append(dict(kwargs))
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(q35_norm, "sm100_rms_norm_forward", _spy_fwd)

    # 1. Hidden [N, 2048] forward + backward
    x = (torch.randn((seq_len, 2048), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    w = (torch.randn((2048,), generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device)
    y = q35_norm.qwen35_zero_centered_rms_norm_forward(x, w, eps=1e-6)
    dy = (torch.randn((seq_len, 2048), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    dx, dw = common_rms.sm100_rms_norm_backward(
        x, dy, w, 1e-6, needs_input_grad=True, needs_weight_grad=True, zero_centered=True,
    )

    # 2. Strided 3D packed-QKV rollout q_norm [N, 16, 256] view (token_stride=9216, head_stride=512).
    qkv = (torch.randn((seq_len, 9216), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    q_view = qkv[:, :8192].view(seq_len, 16, 512)[:, :, :256]
    wq = (torch.randn((256,), generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device)
    yq = q35_norm.qwen35_zero_centered_rms_norm_forward(q_view, wq, eps=1e-6)
    torch.cuda.synchronize()

    assert len(recorded_kwargs) == 2
    x0, c0, h0, _ts0, _rs0 = recorded_kwargs[0]["resolved_layout"]
    x1, c1, h1, ts1, rs1 = recorded_kwargs[1]["resolved_layout"]
    assert x0.data_ptr() == x.data_ptr() and c0 is True and h0 == 0
    assert x1.data_ptr() == q_view.data_ptr() and c1 is False and h1 == 16 and ts1 == 9216 and rs1 == 512

    # 0-ULP slice invariance on first 4 and last 4 tokens.
    y_tail = q35_norm.qwen35_zero_centered_rms_norm_forward(x[-4:].contiguous(), w, eps=1e-6)
    yq_tail = q35_norm.qwen35_zero_centered_rms_norm_forward(q_view[-4:].contiguous(), wq, eps=1e-6)
    assert _diff_bits(y[-4:], y_tail) == 0
    assert _diff_bits(yq[-4:], yq_tail) == 0

    # Gate 2 numerical fidelity vs FP32 PyTorch oracle on hidden forward & backward.
    with torch.enable_grad():
        xr = x.detach().float().requires_grad_(True)
        wr = w.detach().float().requires_grad_(True)
        yr = xr * torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + wr)
        dx_ref, dw_ref = torch.autograd.grad(yr, (xr, wr), dy.float())
    assert _cosine_f64(y, yr) > 0.9999
    assert _cosine_f64(dx, dx_ref) > 0.9995
    assert _cosine_f64(dw, dw_ref) > 0.9995


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _GEMMA4_BWD_PLUS1_LENGTHS_TIERED)
def test_gemma4_d512_bwd_sm100_plus1_no_triton_fallback(monkeypatch, seq_len: int) -> None:
    """Causal Gemma 4 D=512 backward must route to SM100 CuTe bwd_sm100 (never Triton) on +1 lengths."""
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        gemma4_invariant_frontier_attention,
    )
    from invariant_kernel.kernels.gemma4.attention import (
        bwd_sm100,
        training_attention,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(7700 + seq_len)
    q = (torch.randn((1, 16, seq_len, 512), generator=gen, dtype=torch.float32) * (512 ** -0.5)).bfloat16().to(device).requires_grad_(True)
    k = (torch.randn((1, 2, seq_len, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).requires_grad_(True)
    v = (torch.randn((1, 2, seq_len, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).requires_grad_(True)
    do = (torch.randn((1, seq_len, 16, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)

    orig_bwd_sm100 = bwd_sm100.gemma4_d512_backward_sm100
    sm100_calls = 0

    def _spy_sm100(*args, **kwargs):
        nonlocal sm100_calls
        sm100_calls += 1
        return orig_bwd_sm100(*args, **kwargs)

    class _ForbiddenTritonKernel:
        def __init__(self, label: str):
            self.label = label

        def __getitem__(self, _grid):
            raise AssertionError(
                f"Gemma 4 global D=512 backward fell back to slow Triton {self.label} at N={seq_len}"
            )

    monkeypatch.setattr(bwd_sm100, "gemma4_d512_backward_sm100", _spy_sm100)
    monkeypatch.setattr(
        training_attention, "_flash_attn_gqa_bwd_dq_kernel", _ForbiddenTritonKernel("_bwd_dq"),
    )
    monkeypatch.setattr(
        training_attention, "_flash_attn_gqa_bwd_dkv_packed_kernel", _ForbiddenTritonKernel("_bwd_dkv_packed"),
    )

    out, _ = gemma4_invariant_frontier_attention(
        SimpleNamespace(is_causal=True), q, k, v, None, scaling=1.0, sliding_window=0,
    )
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
    torch.cuda.synchronize()

    assert sm100_calls == 1, f"expected bwd_sm100 to handle N={seq_len}, got {sm100_calls} calls"
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()

    if seq_len <= 1025:
        qr, kr, vr = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
            o_ref = F.scaled_dot_product_attention(
                qr, kr.repeat_interleave(8, dim=1), vr.repeat_interleave(8, dim=1),
                is_causal=True, scale=1.0,
            )
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(o_ref, (qr, kr, vr), do.permute(0, 2, 1, 3))
        for name, cand_g, ref_g in (("dq", dq, dq_ref), ("dk", dk, dk_ref), ("dv", dv, dv_ref)):
            cos = _cosine_f64(cand_g, ref_g)
            assert cos > 0.999, f"Gemma 4 D=512 {name} cosine={cos:.6f} at N={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_gemma4_d512_bwd_sm100_packed_ragged_no_triton_fallback(monkeypatch) -> None:
    """Packed ragged causal segments [193, 513, 1025] must each dispatch to bwd_sm100 (never Triton)."""
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        gemma4_invariant_frontier_attention,
    )
    from invariant_kernel.kernels.gemma4.attention import (
        bwd_sm100,
        training_attention,
    )

    device = torch.device("cuda")
    total_len = 193 + 513 + 1025
    layout = (((0, 193), (193, 706), (706, total_len)),)
    gen = torch.Generator(device="cpu").manual_seed(7799)
    q = (torch.randn((1, 16, total_len, 512), generator=gen, dtype=torch.float32) * (512 ** -0.5)).bfloat16().to(device).requires_grad_(True)
    k = (torch.randn((1, 2, total_len, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).requires_grad_(True)
    v = (torch.randn((1, 2, total_len, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).requires_grad_(True)
    do = (torch.randn((1, total_len, 16, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)

    orig_bwd_sm100 = bwd_sm100.gemma4_d512_backward_sm100_varlen
    sm100_calls = 0

    def _spy_sm100(*args, **kwargs):
        nonlocal sm100_calls
        sm100_calls += 1
        return orig_bwd_sm100(*args, **kwargs)

    class _ForbiddenTritonKernel:
        def __getitem__(self, _grid):
            raise AssertionError("Packed Gemma 4 D=512 backward fell back to slow Triton kernel")

    monkeypatch.setattr(bwd_sm100, "gemma4_d512_backward_sm100_varlen", _spy_sm100)
    monkeypatch.setattr(training_attention, "_flash_attn_gqa_bwd_dq_kernel", _ForbiddenTritonKernel())
    monkeypatch.setattr(training_attention, "_flash_attn_gqa_bwd_dkv_packed_kernel", _ForbiddenTritonKernel())

    out, _ = gemma4_invariant_frontier_attention(
        SimpleNamespace(is_causal=True), q, k, v, None, scaling=1.0, sliding_window=0,
        _gemma4_invariant_sequence_layout=layout,
    )
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
    torch.cuda.synchronize()
    assert sm100_calls == 1
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _GEMMA4_SWA_BWD_PLUS1_LENGTHS_TIERED)
def test_gemma4_cute_swa_backward_plus1_no_triton_fallback(monkeypatch, seq_len: int) -> None:
    """Causal Gemma 4 SWA backward must route to SM100 CuTe (never Triton fallback) for all N >= 16."""
    from invariant_kernel.integrations.transformers.gemma4 import (
        cute_swa_backward,
        invariant_attention,
    )
    from invariant_kernel.kernels.gemma4.swa import backward_cute

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(8800 + seq_len)
    q = (torch.randn((1, 16, seq_len, 256), generator=gen, dtype=torch.float32) * (256 ** -0.5)).bfloat16().to(device).requires_grad_(True)
    k = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).requires_grad_(True)
    v = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device).requires_grad_(True)
    do = (torch.randn((1, seq_len, 16, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)

    orig_cute_bwd = backward_cute.gemma4_swa_backward_cute
    cute_calls = 0

    def _spy_cute_bwd(*args, **kwargs):
        nonlocal cute_calls
        cute_calls += 1
        return orig_cute_bwd(*args, **kwargs)

    def _forbid_triton_fallback(*args, **kwargs):
        raise AssertionError(
            f"Gemma 4 SWA backward fell back to slow Triton _original_backward at N={seq_len}"
        )

    monkeypatch.setattr(
        invariant_attention._InvariantFrontierAttention,
        "backward",
        staticmethod(cute_swa_backward._cute_swa_backward),
    )
    monkeypatch.setattr(cute_swa_backward, "_original_backward", _forbid_triton_fallback)
    monkeypatch.setattr(backward_cute, "gemma4_swa_backward_cute", _spy_cute_bwd)

    out, _ = invariant_attention.gemma4_invariant_frontier_attention(
        SimpleNamespace(is_causal=True), q, k, v, None, scaling=1.0, sliding_window=1024,
    )
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
    torch.cuda.synchronize()

    assert cute_calls == 1, f"expected gemma4_swa_backward_cute at N={seq_len}, got {cute_calls} calls"
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()

    if seq_len <= 1025:
        qr, kr, vr = [t.detach().float().clone().requires_grad_(True) for t in (q, k, v)]
        idx = torch.arange(seq_len, device=device)
        valid = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) < 1024)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            o_ref = F.scaled_dot_product_attention(
                qr, kr.repeat_interleave(2, dim=1), vr.repeat_interleave(2, dim=1),
                attn_mask=valid[None, None], is_causal=False, scale=1.0,
            )
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(
            o_ref, (qr, kr, vr), do.float().permute(0, 2, 1, 3)
        )
        for name, cand_g, ref_g in (("dq", dq, dq_ref), ("dk", dk, dk_ref), ("dv", dv, dv_ref)):
            cos = _cosine_f64(cand_g, ref_g)
            assert cos > 0.999, f"Gemma 4 SWA CuTe {name} cosine={cos:.6f} at N={seq_len}"


# ===========================================================================
# 4. GPU +1 route-assertion & parity tests: Qwen3.8 on SM100
# ===========================================================================

_QSA_PLUS1_LENGTHS = (193, 513, 1025, 8193, 16385)
_SWA_FWD_PLUS1_LENGTHS = (193, 513, 1025, 8193, 16385)
_QSA_PLUS1_LENGTHS_TIERED = _tier_lengths(_QSA_PLUS1_LENGTHS, (193, 8193))
_SWA_FWD_PLUS1_LENGTHS_TIERED = _tier_lengths(_SWA_FWD_PLUS1_LENGTHS, (193, 1025))


class _ForbiddenKernel:
    """Drop-in Triton/Gluon kernel sentinel that fails closed on indexing or call."""

    def __init__(self, label: str):
        self.label = label

    def __getitem__(self, _grid):
        raise AssertionError(f"Unexpected fallback to forbidden kernel {self.label}")

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"Unexpected fallback to forbidden callable {self.label}")


class _SpyKernel:
    """Wrapper around a Triton/Gluon JIT kernel that counts launches."""

    def __init__(self, orig):
        self._orig = orig
        self.calls = 0

    def __getitem__(self, grid):
        launcher = self._orig[grid]

        def _launch(*args, **kwargs):
            self.calls += 1
            return launcher(*args, **kwargs)

        return _launch


def _build_qsa_plus1_routes(length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build valid ascending sink(128)+window(1920) <= 2048 routes of width 2051 for arbitrary length."""
    output_width, token_topk, sink_tokens = 2051, 2048, 128
    routes = torch.full((length, output_width), -1, dtype=torch.int32)
    counts = torch.empty((length,), dtype=torch.int32)
    n_dense = min(length, token_topk)
    if n_dense > 0:
        q_dense = torch.arange(n_dense, dtype=torch.int32).unsqueeze(1)
        cols = torch.arange(output_width, dtype=torch.int32).unsqueeze(0)
        routes[:n_dense] = torch.where(cols <= q_dense, cols, -1)
        counts[:n_dense] = torch.arange(1, n_dense + 1, dtype=torch.int32)
    if length > token_topk:
        sink_row = torch.arange(sink_tokens, dtype=torch.int32)
        rem_cols = torch.arange(output_width - sink_tokens, dtype=torch.int32).unsqueeze(0)
        q_sp = torch.arange(token_topk, length, dtype=torch.int32)
        win_start = ((q_sp // 128) - 14) * 128
        win_len = q_sp - win_start + 1
        counts[token_topk:] = sink_tokens + win_len
        routes[token_topk:, :sink_tokens] = sink_row
        vals = win_start.unsqueeze(1) + rem_cols
        routes[token_topk:, sink_tokens:] = torch.where(rem_cols < win_len.unsqueeze(1), vals, -1)
    return routes.to(device), counts.to(device)


def _build_qsa_decode_routes(batch: int, kv_len: int, device: torch.device) -> torch.Tensor:
    """Build valid ascending decode routes at position kv_len - 1 (width 2051) for arbitrary +1 kv_len."""
    output_width, token_topk, sink_tokens, window_tokens = 2051, 2048, 128, 1920
    if kv_len <= token_topk:
        tok = torch.arange(kv_len, dtype=torch.int32)
    else:
        tok = torch.cat([
            torch.arange(sink_tokens, dtype=torch.int32),
            torch.arange(kv_len - window_tokens, kv_len, dtype=torch.int32),
        ])
    row = torch.full((output_width,), -1, dtype=torch.int32)
    row[: tok.numel()] = tok
    return row.unsqueeze(0).expand(batch, -1).contiguous().to(device)


def _make_qwen38_qsa_paged_kv(
    k_contig: torch.Tensor,
    v_contig: torch.Tensor,
    *,
    page_size: int = 64,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [B, K, 1, 256] K/V into randomized NHD page-64 cache with NaN unused tails."""
    device = k_contig.device
    batch, kv_len = k_contig.shape[:2]
    pages_per_req = (kv_len + page_size - 1) // page_size
    total_pages = batch * pages_per_req + 2
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    bt = perm[: batch * pages_per_req].view(batch, pages_per_req).contiguous().to(device)
    kp = torch.full((total_pages, page_size, 1, 256), float("nan"), device=device, dtype=torch.bfloat16)
    vp = torch.full_like(kp, float("nan"))
    full_pages = kv_len // page_size
    rem = kv_len % page_size
    if full_pages > 0:
        pids = bt[:, :full_pages].reshape(-1).long()
        kp[pids] = k_contig[:, : full_pages * page_size].reshape(batch * full_pages, page_size, 1, 256)
        vp[pids] = v_contig[:, : full_pages * page_size].reshape(batch * full_pages, page_size, 1, 256)
    if rem > 0:
        last_pids = bt[:, full_pages].long()
        kp[last_pids, :rem] = k_contig[:, full_pages * page_size : kv_len]
        vp[last_pids, :rem] = v_contig[:, full_pages * page_size : kv_len]
    return kp, vp, bt


def _make_gemma4_swa_paged_kv(
    k_bhnd: torch.Tensor,
    v_bhnd: torch.Tensor,
    *,
    page_size: int = 16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack BHND [B, 8, K, 256] into randomized NHD page-16 cache with NaN partial-page tails."""
    device = k_bhnd.device
    batch, hkv, kv_len, head_dim = k_bhnd.shape
    pages_per_req = (kv_len + page_size - 1) // page_size
    total_pages = batch * pages_per_req + 2
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    bt = perm[: batch * pages_per_req].view(batch, pages_per_req).contiguous().to(device)
    kp = torch.full((total_pages, page_size, hkv, head_dim), float("nan"), device=device, dtype=torch.bfloat16)
    vp = torch.full_like(kp, float("nan"))
    k_bnhd = k_bhnd.permute(0, 2, 1, 3).contiguous()
    v_bnhd = v_bhnd.permute(0, 2, 1, 3).contiguous()
    full_pages = kv_len // page_size
    rem = kv_len % page_size
    if full_pages > 0:
        pids = bt[:, :full_pages].reshape(-1).long()
        kp[pids] = k_bnhd[:, : full_pages * page_size].reshape(batch * full_pages, page_size, hkv, head_dim)
        vp[pids] = v_bnhd[:, : full_pages * page_size].reshape(batch * full_pages, page_size, hkv, head_dim)
    if rem > 0:
        last_pids = bt[:, full_pages].long()
        kp[last_pids, :rem] = k_bnhd[:, full_pages * page_size : kv_len]
        vp[last_pids, :rem] = v_bnhd[:, full_pages * page_size : kv_len]
    return kp, vp, bt


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _QSA_PLUS1_LENGTHS_TIERED)
def test_qwen38_qsa_prefill_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.8 QSA paged prefill, contiguous F, and backward stay on SM100 CuTe with P==D==F 0-ULP parity."""
    from invariant_kernel.kernels.qwen38.qsa import (
        backward as qsa_bwd_pkg,
        contiguous as qsa_contig,
        cute_fwd as qsa_cute_fwd,
        qsa as qsa_paged,
    )
    from invariant_kernel.kernels.qwen38.qsa.backward import _bridge as qsa_bwd_bridge

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9100 + seq_len)
    q_f = (torch.randn((seq_len, 24, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    k_f = (torch.randn((seq_len, 2, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_f = (torch.randn((seq_len, 2, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    g_f = (torch.randn((seq_len, 24, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    q_p = q_f[:, :6, :].contiguous()
    k_p = k_f[:, :1, :].contiguous()
    v_p = v_f[:, :1, :].contiguous()
    kp, vp, bt = _make_qwen38_qsa_paged_kv(k_p.unsqueeze(0), v_p.unsqueeze(0), page_size=64, seed=seq_len)
    routes, counts = _build_qsa_plus1_routes(seq_len, device)
    t2r = torch.zeros((seq_len,), dtype=torch.int32, device=device)

    orig_cute_paged = qsa_cute_fwd.try_qwen38_qsa_cute_paged_forward
    orig_cute_contig = qsa_cute_fwd.try_qwen38_qsa_cute_contiguous_forward
    orig_bwd_bridge = qsa_bwd_bridge.run_qsa_d256_backward
    paged_calls = 0
    contig_calls = 0
    bwd_calls = 0

    def _spy_paged(*args, **kwargs):
        nonlocal paged_calls
        paged_calls += 1
        ok = orig_cute_paged(*args, **kwargs)
        assert ok is True, f"try_qwen38_qsa_cute_paged_forward declined at N={seq_len}"
        return ok

    def _spy_contig(*args, **kwargs):
        nonlocal contig_calls
        contig_calls += 1
        ok = orig_cute_contig(*args, **kwargs)
        assert ok is True, f"try_qwen38_qsa_cute_contiguous_forward declined at N={seq_len}"
        return ok

    def _spy_bwd(*args, **kwargs):
        nonlocal bwd_calls
        bwd_calls += 1
        return orig_bwd_bridge(*args, **kwargs)

    monkeypatch.setattr(qsa_cute_fwd, "try_qwen38_qsa_cute_paged_forward", _spy_paged)
    monkeypatch.setattr(qsa_cute_fwd, "try_qwen38_qsa_cute_contiguous_forward", _spy_contig)
    monkeypatch.setattr(qsa_bwd_bridge, "run_qsa_d256_backward", _spy_bwd)
    monkeypatch.setattr(qsa_paged, "_qwen38_qsa_fake_split_sparse_paged_attention", _ForbiddenKernel("qsa_fake_split"))
    monkeypatch.setattr(qsa_paged, "_qwen38_qsa_split_paged_partial_kernel", _ForbiddenKernel("qsa_split_paged_partial"))
    monkeypatch.setattr(qsa_paged, "_qwen38_qsa_sequential_merge_kernel", _ForbiddenKernel("qsa_seq_merge"))
    monkeypatch.setattr(qsa_paged, "_NATIVE_PARTIAL_KERNEL", _ForbiddenKernel("qsa_native_partial"))
    monkeypatch.setattr(qsa_paged, "_NATIVE_MERGE_KERNEL", _ForbiddenKernel("qsa_native_merge"))
    monkeypatch.setattr(qsa_contig, "_qwen38_qsa_fixed_sparse_contiguous_kernel", _ForbiddenKernel("qsa_contig_triton"))
    monkeypatch.setattr(qsa_contig, "_qwen38_qsa_contiguous_splitk_kernel", _ForbiddenKernel("qsa_contig_splitk"))
    monkeypatch.setattr(qsa_contig, "_qwen38_qsa_contiguous_seq_merge_kernel", _ForbiddenKernel("qsa_contig_merge"))

    out_p = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_p, kp, vp, routes, bt, t2r)
    gated_f, ungated_f, lse_f = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q_f, k_f, v_f, routes, gate=g_f, return_aux=True,
    )
    # Single-token paged decode at the final +1 token (rows=1 -> split-8 CuTe decode).
    out_d_last = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(
        q_p[-1:].contiguous(), kp, vp, routes[-1:].contiguous(), bt, t2r[-1:].contiguous(),
    )
    do_f = (torch.randn((seq_len, 24, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    dq, dk, dv = qsa_bwd_pkg.qsa_backward(
        q_f.unsqueeze(0), k_f.unsqueeze(0), v_f.unsqueeze(0),
        ungated_f.unsqueeze(0), do_f.unsqueeze(0), lse_f.unsqueeze(0),
        routes.unsqueeze(0), counts.unsqueeze(0),
    )
    torch.cuda.synchronize()

    assert paged_calls == 2 and contig_calls == 1 and bwd_calls == 1
    assert torch.isfinite(out_p).all() and torch.isfinite(gated_f).all() and torch.isfinite(lse_f).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert _diff_bits(out_p, ungated_f[:, :6, :]) == 0, f"QSA P vs F 0-ULP mismatch at N={seq_len}"
    assert _diff_bits(out_p[-1:], out_d_last) == 0, f"QSA P vs D(+1 tail) 0-ULP mismatch at N={seq_len}"

    if seq_len <= 1025:
        qr = q_f.transpose(0, 1).unsqueeze(0).float().detach().requires_grad_(True)
        kr = k_f.transpose(0, 1).unsqueeze(0).float().detach().requires_grad_(True)
        vr = v_f.transpose(0, 1).unsqueeze(0).float().detach().requires_grad_(True)
        with torch.enable_grad():
            o_ref = F.scaled_dot_product_attention(
                qr, kr.repeat_interleave(12, dim=1), vr.repeat_interleave(12, dim=1),
                is_causal=True, scale=1.0 / 16.0,
            )
            dq_ref, dk_ref, dv_ref = torch.autograd.grad(
                o_ref, (qr, kr, vr), do_f.transpose(0, 1).unsqueeze(0).float(),
            )
        o_ref_nhd = o_ref[0].transpose(0, 1)
        assert _cosine_f64(ungated_f, o_ref_nhd) > 0.9999
        assert _cosine_f64(out_p, o_ref_nhd[:, :6, :]) > 0.9999
        assert _cosine_f64(dq[0].transpose(0, 1).unsqueeze(0), dq_ref) > 0.999
        assert _cosine_f64(dk[0].transpose(0, 1).unsqueeze(0), dk_ref) > 0.999
        assert _cosine_f64(dv[0].transpose(0, 1).unsqueeze(0), dv_ref) > 0.999


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "batch,kv_len",
    _tier_cases(
        (
            (1, 193),
            (2, 513),
            (8, 1025),
            (8, 8193),
            (8, 16385),
            (2, 35841),
        ),
        default=((1, 193), (8, 8193)),
    ),
)
def test_qwen38_qsa_decode_plus1_route_and_parity(monkeypatch, batch: int, kv_len: int) -> None:
    """Qwen3.8 QSA paged decode takes SM100 CuTe split-8 + merge (never Triton) with 0-ULP/Gate-2 parity."""
    from invariant_kernel.kernels.qwen38.qsa import (
        contiguous as qsa_contig,
        cute_fwd as qsa_cute_fwd,
        qsa as qsa_paged,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9200 + batch * 131 + kv_len)
    q_d = (torch.randn((batch, 6, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    k_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_c = (torch.randn((batch, kv_len, 1, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    kp, vp, bt = _make_qwen38_qsa_paged_kv(k_c, v_c, page_size=64, seed=batch * 97 + kv_len)
    routes = _build_qsa_decode_routes(batch, kv_len, device)
    t2r = torch.arange(batch, dtype=torch.int32, device=device)

    orig_cute_paged = qsa_cute_fwd.try_qwen38_qsa_cute_paged_forward
    orig_compile_decode = qsa_cute_fwd._compile_qsa_cute_decode
    paged_calls = 0
    dec_calls = 0

    def _spy_paged(*args, **kwargs):
        nonlocal paged_calls
        paged_calls += 1
        ok = orig_cute_paged(*args, **kwargs)
        assert ok is True
        return ok

    def _spy_compile_decode(*args, **kwargs):
        nonlocal dec_calls
        dec_calls += 1
        return orig_compile_decode(*args, **kwargs)

    monkeypatch.setattr(qsa_cute_fwd, "try_qwen38_qsa_cute_paged_forward", _spy_paged)
    monkeypatch.setattr(qsa_cute_fwd, "_compile_qsa_cute_decode", _spy_compile_decode)
    monkeypatch.setattr(qsa_paged, "_qwen38_qsa_fake_split_sparse_paged_attention", _ForbiddenKernel("qsa_fake_split"))
    monkeypatch.setattr(qsa_paged, "_qwen38_qsa_split_paged_partial_kernel", _ForbiddenKernel("qsa_split_paged_partial"))
    monkeypatch.setattr(qsa_paged, "_qwen38_qsa_sequential_merge_kernel", _ForbiddenKernel("qsa_seq_merge"))
    monkeypatch.setattr(qsa_paged, "_NATIVE_PARTIAL_KERNEL", _ForbiddenKernel("qsa_native_partial"))
    monkeypatch.setattr(qsa_paged, "_NATIVE_MERGE_KERNEL", _ForbiddenKernel("qsa_native_merge"))

    out_dec = qsa_paged.qwen38_qsa_fixed_sparse_paged_attention(q_d, kp, vp, routes, bt, t2r)
    torch.cuda.synchronize()
    assert paged_calls == 1 and dec_calls == 1
    assert torch.isfinite(out_dec).all()

    # 0-ULP D == F parity against contiguous CuTe forward on identical routes.
    q_24 = torch.zeros((batch, 24, 256), dtype=torch.bfloat16, device=device)
    q_24[:, :6, :] = q_d
    k_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
    v_flat = torch.zeros((batch * kv_len, 2, 256), dtype=torch.bfloat16, device=device)
    k_flat[:, :1, :] = k_c.reshape(batch * kv_len, 1, 256)
    v_flat[:, :1, :] = v_c.reshape(batch * kv_len, 1, 256)
    seq_starts = torch.arange(batch, dtype=torch.int64, device=device) * kv_len
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    out_contig = qsa_contig.qwen38_qsa_fixed_sparse_contiguous_attention(
        q_24, k_flat, v_flat, routes, seq_starts, seq_lens, t2r,
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_dec, out_contig[:, :6, :]) == 0, f"QSA decode vs contig 0-ULP mismatch at B={batch}, KV={kv_len}"

    # Gate 2 semantic parity against FP32 sparse attention oracle on request 0 (includes final +1 token).
    valid_idx = routes[0][routes[0] >= 0].long()
    q0 = q_d[0].float()
    k0 = k_c[0, valid_idx, 0].float()
    v0 = v_c[0, valid_idx, 0].float()
    scores = (q0 @ k0.T) * (1.0 / 16.0)
    ref0 = torch.softmax(scores, dim=-1) @ v0
    assert _cosine_f64(out_dec[0], ref0) > 0.9999, f"QSA decode Gate-2 mismatch at B={batch}, KV={kv_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen38_gdn_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.8 GDN (gqa=3: Hk=16/Hv=48 train & Hk=4/Hv=12 rollout) stays on SM100 CuTe fwd/bwd on +1 lengths."""
    from invariant_kernel.kernels.gdn import (
        causal_wy_prefill,
        chunk_synced,
        fla_backward,
        ops as gdn_ops,
        sm100_backward,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9300 + seq_len)
    q = (torch.randn((1, seq_len, 16, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    k = (torch.randn((1, seq_len, 16, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    v = (torch.randn((1, seq_len, 48, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    a = (torch.randn((1, seq_len, 48), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    b = (torch.randn((1, seq_len, 48), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    A_log = torch.log(torch.empty((48,), dtype=torch.float32).uniform_(1.0, 8.0, generator=gen)).to(device)
    dt_bias = (torch.randn((48,), generator=gen, dtype=torch.float32) * 0.1).to(device)
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

    orig_causal_wy = causal_wy_prefill.causal_wy_prefill_fwd
    orig_pool_core = gdn_ops.gdn_native_core_kernel
    cute_calls = 0

    def _spy_causal_wy(*args, **kwargs):
        nonlocal cute_calls
        cute_calls += 1
        return orig_causal_wy(*args, **kwargs)

    def _forbid_pool_core(*_args, **_kwargs):
        raise AssertionError(f"Qwen3.8 GDN forward unexpectedly fell back to gdn_native_core_kernel at N={seq_len}")

    monkeypatch.setattr(causal_wy_prefill, "causal_wy_prefill_fwd", _spy_causal_wy)
    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", _forbid_pool_core)
    out_bf16 = chunk_synced.gdn_native_chunk_synced_fwd(
        q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu, chunk_size=64,
    )
    out_tp4_bf16 = chunk_synced.gdn_native_chunk_synced_fwd(
        q[:, :, :4].contiguous(), k[:, :, :4].contiguous(), v[:, :, :12].contiguous(),
        a[:, :, :12].contiguous(), b[:, :, :12].contiguous(),
        A_log[:12].contiguous(), dt_bias[:12].contiguous(),
        cu_seqlens=cu, chunk_size=64,
    )
    assert cute_calls >= 2

    monkeypatch.setattr(gdn_ops, "gdn_native_core_kernel", orig_pool_core)
    out_pool = chunk_synced.gdn_native_chunk_synced_fwd(
        q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu, chunk_size=64, state_mode="pool",
    )
    torch.cuda.synchronize()
    assert _cosine_f64(out_bf16, out_pool) > 0.9999, f"Qwen3.8 GDN Causal-WY vs pool Gate-2 mismatch at N={seq_len}"
    assert _diff_bits(out_tp4_bf16, out_bf16[:, :, :12]) == 0, f"Qwen3.8 GDN TP4 vs full-head mismatch at N={seq_len}"

    from invariant_kernel.kernels.gdn import cute_bwd

    do = (torch.randn((1, seq_len, 48, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    orig_sm100_vjp = sm100_backward.sm100_gdn_native_core_vjp
    orig_cute_kkt = cute_bwd.cute_kkt_solve_64_sm100
    orig_cute_h = cute_bwd.cute_recompute_h_sm100
    orig_cute_bwd = cute_bwd.cute_fused_gdr_bwd_sm100
    bwd_calls = 0
    cute_calls = {"kkt": 0, "h": 0, "bwd": 0}

    def _spy_sm100_vjp(*args, **kwargs):
        nonlocal bwd_calls
        bwd_calls += 1
        return orig_sm100_vjp(*args, **kwargs)

    def _spy_cute(key, fn):
        def _wrap(*args, **kwargs):
            cute_calls[key] += 1
            return fn(*args, **kwargs)
        return _wrap

    def _forbid_fla(*_args, **_kwargs):
        raise AssertionError(f"Qwen3.8 GDN backward unexpectedly fell back to external FLA at N={seq_len}")

    monkeypatch.setattr(sm100_backward, "sm100_gdn_native_core_vjp", _spy_sm100_vjp)
    monkeypatch.setattr(cute_bwd, "cute_kkt_solve_64_sm100", _spy_cute("kkt", orig_cute_kkt))
    monkeypatch.setattr(cute_bwd, "cute_recompute_h_sm100", _spy_cute("h", orig_cute_h))
    monkeypatch.setattr(cute_bwd, "cute_fused_gdr_bwd_sm100", _spy_cute("bwd", orig_cute_bwd))
    monkeypatch.setattr(fla_backward, "get_fla_chunk_backward", _forbid_fla)
    grads = fla_backward.fla_native_core_vjp(
        q, k, v, a.squeeze(0), b.squeeze(0), A_log, dt_bias, do, None, cu, 64,
    )
    torch.cuda.synchronize()
    assert bwd_calls == 1
    assert cute_calls == {"kkt": 1, "h": 1, "bwd": 1}, f"Qwen3.8 GDN backward missed CuTe SM100 path at N={seq_len}: {cute_calls}"
    assert len(grads) == 7 and all(torch.isfinite(t).all() for t in grads)

    if seq_len <= 1025:
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a.squeeze(0), b.squeeze(0), A_log, dt_bias)]
        with torch.enable_grad():
            o_ref = gdn_ops._eager_native_composition(*leaves, cu, 64)
            ref_grads = torch.autograd.grad(o_ref, leaves, do.float())
        for name, gr, gc in zip(("dq", "dk", "dv", "da", "db", "dA_log", "ddt_bias"), ref_grads, grads, strict=True):
            cos = _cosine_f64(gr.to(gc.dtype), gc)
            assert cos > 0.999, f"Qwen3.8 GDN backward {name} cosine={cos:.6f} at N={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen38_gated_residual_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.8 GR (hc_norm + S10 down/inject/merged + SM100 up, fwd+bwd) stays on SM100 with 0-ULP/Gate-2 parity."""
    from invariant_kernel.kernels.common.linear import sm100_core
    from invariant_kernel.kernels.qwen38.gr import gated_residual as gr_mod, virtual as gr_virtual
    from invariant_kernel.kernels.qwen38.gr.virtual import explicit_pdl as gr_pdl

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(9400 + seq_len)

    # 1. 4-stream grouped zero-centered RMSNorm [N, 10240] forward + SM100 backward.
    orig_norm_bwd = gr_mod._run_sm100_grouped_rms_norm_backward
    norm_bwd_calls = 0

    def _spy_norm_bwd(*args, **kwargs):
        nonlocal norm_bwd_calls
        norm_bwd_calls += 1
        return orig_norm_bwd(*args, **kwargs)

    monkeypatch.setattr(gr_mod, "_run_sm100_grouped_rms_norm_backward", _spy_norm_bwd)
    x_norm = (torch.randn((seq_len, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w_norm = (torch.randn((10240,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    dy_norm = torch.randn((seq_len, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    y_norm = gr_mod.qwen38_gr_grouped_rms_norm_forward(x_norm, w_norm, eps=1e-6)
    dx_norm, dw_norm = torch.autograd.grad(y_norm, (x_norm, w_norm), dy_norm)
    y_norm_tail = gr_mod.qwen38_gr_grouped_rms_norm_forward(x_norm.detach()[-4:].contiguous(), w_norm.detach(), eps=1e-6)
    torch.cuda.synchronize()

    assert norm_bwd_calls == 1
    assert _diff_bits(y_norm.detach()[-4:], y_norm_tail) == 0, f"GR hc_norm tail slice mismatch at N={seq_len}"
    if seq_len <= 1025:
        with torch.enable_grad():
            xr = x_norm.detach().float().view(seq_len, 4, 2560).requires_grad_(True)
            wr = w_norm.detach().float().view(1, 4, 2560).requires_grad_(True)
            yr = xr * torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + wr)
            dx_r, dw_r = torch.autograd.grad(yr, (xr, wr), dy_norm.float().view(seq_len, 4, 2560))
        assert _cosine_f64(y_norm, yr.view(seq_len, 10240)) > 0.9999
        assert _cosine_f64(dx_norm, dx_r.view(seq_len, 10240)) > 0.9995
        assert _cosine_f64(dw_norm, dw_r.view(10240)) > 0.9995
    del x_norm, w_norm, dy_norm, y_norm, dx_norm, dw_norm, y_norm_tail

    # 2. GR linear projections: forbid Triton persistent fallback; spy Virtual-S10 / explicit PDL / SM100 up.
    orig_virt = gr_virtual.virtual_gemm
    orig_pdl = gr_pdl.explicit_gemm_pdl
    orig_spec = sm100_core.run_sm100_spec_into
    virt_calls = 0
    pdl_calls = 0
    up_calls = 0

    def _spy_virt(*args, **kwargs):
        nonlocal virt_calls
        virt_calls += 1
        return orig_virt(*args, **kwargs)

    def _spy_pdl(*args, **kwargs):
        nonlocal pdl_calls
        pdl_calls += 1
        return orig_pdl(*args, **kwargs)

    def _spy_spec(*args, **kwargs):
        nonlocal up_calls
        up_calls += 1
        return orig_spec(*args, **kwargs)

    monkeypatch.setattr(gr_mod, "_qwen38_gr_persistent_matmul_kernel", _ForbiddenKernel("gr_persistent_triton"))
    monkeypatch.setattr(gr_virtual, "virtual_gemm", _spy_virt)
    monkeypatch.setattr(gr_pdl, "explicit_gemm_pdl", _spy_pdl)
    monkeypatch.setattr(sm100_core, "run_sm100_spec_into", _spy_spec)

    # K=10240 Virtual-S10 / explicit PDL shapes: down(320), inject(4), merged(336).
    x_10k = (torch.randn((seq_len, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    for n in (320, 4, 336):
        w_n = (torch.randn((n, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
        y_n = gr_mod.qwen38_gr_linear_forward(x_10k, w_n)
        dy_n = torch.randn((seq_len, n), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        dx_n, dw_n = torch.autograd.grad(y_n, (x_10k, w_n), dy_n)
        y_tail = gr_mod.qwen38_gr_linear_forward(x_10k.detach()[-4:].contiguous(), w_n.detach())
        torch.cuda.synchronize()
        assert torch.isfinite(y_n).all() and torch.isfinite(dx_n).all() and torch.isfinite(dw_n).all()
        assert _diff_bits(y_n.detach()[-4:], y_tail) == 0, f"GR linear ({n},10240) 0-ULP slice mismatch at N={seq_len}"
        if seq_len <= 1025:
            with torch.enable_grad():
                xr = x_10k.detach().float().requires_grad_(True)
                wr = w_n.detach().float().requires_grad_(True)
                yr = F.linear(xr, wr)
                dx_r, dw_r = torch.autograd.grad(yr, (xr, wr), dy_n.float())
            assert _cosine_f64(y_n, yr) > 0.9999
            assert _cosine_f64(dx_n, dx_r) > 0.9999
            assert _cosine_f64(dw_n, dw_r) > 0.9999

    expected_virt = 3 if seq_len >= 2048 else (2 if seq_len > 384 else 0)
    assert virt_calls == expected_virt, f"GR virtual_gemm calls={virt_calls}, expected {expected_virt} at N={seq_len}"
    assert pdl_calls >= (5 if seq_len <= 384 else 3)
    del x_10k

    # K=320 short-K up projection (10240, 320): QuACK SM100 for <=16384, DeepGEMM for >16384.
    if seq_len > 16384:
        pytest.importorskip("deep_gemm")
    x_up = (torch.randn((seq_len, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w_up = (torch.randn((10240, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    y_up = gr_mod.qwen38_gr_linear_forward(x_up, w_up)
    dy_up = torch.randn((seq_len, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    dx_up, dw_up = torch.autograd.grad(y_up, (x_up, w_up), dy_up)
    y_up_tail = gr_mod.qwen38_gr_linear_forward(x_up.detach()[-4:].contiguous(), w_up.detach())
    torch.cuda.synchronize()
    assert up_calls == 2
    assert torch.isfinite(y_up).all() and torch.isfinite(dx_up).all() and torch.isfinite(dw_up).all()
    assert _diff_bits(y_up.detach()[-4:], y_up_tail) == 0, f"GR up (10240,320) 0-ULP slice mismatch at N={seq_len}"
    if seq_len <= 1025:
        with torch.enable_grad():
            xr = x_up.detach().float().requires_grad_(True)
            wr = w_up.detach().float().requires_grad_(True)
            yr = F.linear(xr, wr)
            dx_r, dw_r = torch.autograd.grad(yr, (xr, wr), dy_up.float())
        assert _cosine_f64(y_up, yr) > 0.9999
        assert _cosine_f64(dx_up, dx_r) > 0.9999
        assert _cosine_f64(dw_up, dw_r) > 0.9999


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen38_moe_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.8 MoE (128E local EP4) routes calibrated small-M / QuACK SM100 with 0-ULP/Gate-2 parity."""
    from invariant_kernel.kernels.common.moe import sm100_swiglu as moe_mod
    from invariant_kernel.kernels.qwen38 import moe_complete as q38_moe

    assert moe_mod._HAS_QUACK_SM100, "QuACK SM100 must be installed on B200"

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(9500 + seq_len)
    geom = moe_mod.QWEN38_LOCAL_SM100_MOE
    offset = 128
    x = torch.randn((seq_len, geom.hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    w13 = torch.randn((geom.local_experts, 2 * geom.intermediate, geom.hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((geom.local_experts, geom.hidden, geom.intermediate), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    ids = torch.randint(offset, offset + geom.local_experts, (seq_len, geom.top_k), generator=gen, device=device, dtype=torch.int32)
    ids[-1, ::3] = -1
    wts = torch.softmax(torch.randn((seq_len, geom.top_k), generator=gen, device=device, dtype=torch.float32), dim=-1)

    orig_quack = moe_mod._quack_sm100_forward_impl
    orig_triton = moe_mod._triton_small_m_forward
    orig_direct = moe_mod._w13_swiglu_direct_kernel
    quack_calls = 0
    triton_calls = 0

    def _spy_quack(*args, **kwargs):
        nonlocal quack_calls
        quack_calls += 1
        return orig_quack(*args, **kwargs)

    def _spy_triton(*args, **kwargs):
        nonlocal triton_calls
        triton_calls += 1
        return orig_triton(*args, **kwargs)

    monkeypatch.setattr(moe_mod, "_quack_sm100_forward_impl", _spy_quack)
    monkeypatch.setattr(moe_mod, "_triton_small_m_forward", _spy_triton)
    monkeypatch.setattr(moe_mod, "_w13_swiglu_direct_kernel", _ForbiddenKernel("swiglu_direct_naive"))

    out = q38_moe.qwen38_routed_moe_forward(x, w13, w2, wts, ids, expert_offset=offset)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    if seq_len < geom.quack_cutoff:
        assert triton_calls == 1 and quack_calls == 0
        out_quack = orig_quack(
            x, w13, w2, wts, ids, geom,
            expert_offset=offset, out=torch.empty_like(x), return_state=False,
            ep_tree_leaves=0, shared_leaves=None,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out, out_quack) == 0, f"Qwen3.8 MoE Triton vs QuACK 0-ULP mismatch at M={seq_len}"
        if seq_len == 193:
            ref_rows = []
            for r in range(16):
                acc = torch.zeros((geom.hidden,), dtype=torch.float32, device=device)
                xr = x[r].float()
                for k_i in range(geom.top_k):
                    eid = int(ids[r, k_i].item()) - offset
                    if 0 <= eid < geom.local_experts:
                        gu = F.linear(xr, w13[eid].float())
                        g_v, u_v = gu[: geom.intermediate], gu[geom.intermediate :]
                        act = F.silu(g_v) * u_v
                        acc = acc + F.linear(act, w2[eid].float()) * float(wts[r, k_i].item())
                ref_rows.append(acc)
            assert _cosine_f64(out[:16], torch.stack(ref_rows, dim=0)) > 0.999
    else:
        assert quack_calls == 1 and triton_calls == 0, (
            f"Qwen3.8 MoE at M={seq_len} (>= {geom.quack_cutoff}) must stay on QuACK SM100"
        )
        monkeypatch.setattr(moe_mod, "_triton_small_m_forward", orig_triton)
        monkeypatch.setattr(moe_mod, "_w13_swiglu_direct_kernel", orig_direct)
        probe_idx = [0, 1, seq_len - 2, seq_len - 1]
        if seq_len > 16384:
            probe_idx.extend([16383, 16384])
        idx_t = torch.tensor(sorted(set(probe_idx)), device=device, dtype=torch.long)
        out_slice = q38_moe.qwen38_routed_moe_forward(
            x[idx_t].contiguous(), w13, w2, wts[idx_t].contiguous(), ids[idx_t].contiguous(),
            expert_offset=offset,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out[idx_t], out_slice) == 0, f"Qwen3.8 MoE +1 slice invariance mismatch at M={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _tier_lengths((193, 513, 1025, 3073, 16385), (193, 3073)))
def test_qwen38_complete_moe_512e_plus1_cutoff_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.8 complete 512E MoE crosses its calibrated QuACK cutoff cleanly at +1 lengths with 0-ULP parity."""
    from invariant_kernel.kernels.common.moe import sm100_swiglu as moe_mod
    from invariant_kernel.kernels.qwen38 import moe_complete as q38_moe

    assert moe_mod._HAS_QUACK_SM100, "QuACK SM100 must be installed on B200"

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(9550 + seq_len)
    geom = moe_mod.QWEN38_COMPLETE_SM100_MOE
    x = torch.randn((seq_len, geom.hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    w13 = torch.randn((geom.local_experts, 2 * geom.intermediate, geom.hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((geom.local_experts, geom.hidden, geom.intermediate), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    ids = torch.randint(0, geom.local_experts, (seq_len, geom.top_k), generator=gen, device=device, dtype=torch.int32)
    wts = torch.softmax(torch.randn((seq_len, geom.top_k), generator=gen, device=device, dtype=torch.float32), dim=-1)

    orig_quack = moe_mod._quack_sm100_forward_impl
    orig_triton = moe_mod._triton_small_m_forward
    quack_calls = 0
    triton_calls = 0

    def _spy_quack(*args, **kwargs):
        nonlocal quack_calls
        quack_calls += 1
        return orig_quack(*args, **kwargs)

    def _spy_triton(*args, **kwargs):
        nonlocal triton_calls
        triton_calls += 1
        return orig_triton(*args, **kwargs)

    monkeypatch.setattr(moe_mod, "_quack_sm100_forward_impl", _spy_quack)
    monkeypatch.setattr(moe_mod, "_triton_small_m_forward", _spy_triton)
    out = q38_moe.qwen38_routed_moe_forward(x, w13, w2, wts, ids, ep_tree_leaves=4)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    if seq_len < geom.quack_cutoff:
        assert triton_calls == 1 and quack_calls == 0
        out_quack = orig_quack(
            x, w13, w2, wts, ids, geom,
            expert_offset=0, out=torch.empty_like(x), return_state=False,
            ep_tree_leaves=4, shared_leaves=None,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out, out_quack) == 0
    else:
        assert quack_calls == 1 and triton_calls == 0
        monkeypatch.setattr(moe_mod, "_triton_small_m_forward", orig_triton)
        idx_t = torch.tensor([0, 1, seq_len - 2, seq_len - 1], device=device, dtype=torch.long)
        out_slice = q38_moe.qwen38_routed_moe_forward(
            x[idx_t].contiguous(), w13, w2, wts[idx_t].contiguous(), ids[idx_t].contiguous(),
            ep_tree_leaves=4,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out[idx_t], out_slice) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen38_linear_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.8 dense/strided linear & MoE shared linear stay on SM100 dispatcher (no _fixed_matmul) at 0-ULP."""
    deep_gemm = pytest.importorskip("deep_gemm")
    from invariant_kernel.kernels.qwen38 import (
        linear as q38_linear,
        linear_sm100 as q38_linear_sm100,
        moe_complete as q38_moe,
    )

    device = torch.device("cuda")
    orig_attn_sm100 = q38_linear_sm100.run_qwen38_sm100_linear_into
    orig_moe_sm100 = q38_moe.run_sm100_spec_into
    attn_calls = 0
    moe_calls = 0

    def _spy_attn(*args, **kwargs):
        nonlocal attn_calls
        attn_calls += 1
        return orig_attn_sm100(*args, **kwargs)

    def _spy_moe(*args, **kwargs):
        nonlocal moe_calls
        moe_calls += 1
        return orig_moe_sm100(*args, **kwargs)

    def _forbid_fixed(*_args, **_kwargs):
        raise AssertionError(f"Qwen3.8 SM100-eligible linear unexpectedly fell back to _fixed_matmul at M={seq_len}")

    monkeypatch.setattr(q38_linear_sm100, "run_qwen38_sm100_linear_into", _spy_attn)
    monkeypatch.setattr(q38_moe, "run_sm100_spec_into", _spy_moe)
    monkeypatch.setattr(q38_moe, "_fixed_matmul", _forbid_fixed)

    gen = torch.Generator(device="cpu").manual_seed(9600 + seq_len)
    attn_shapes = ((3584, 2560), (4096, 2560), (640, 2560), (48, 2560))
    for n, k in attn_shapes:
        x = (torch.randn((seq_len, k), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        w = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
        cand = q38_linear.qwen38_bf16_linear_forward(x, w)
        ref = torch.empty_like(cand)
        deep_gemm.bf16_gemm_nt(x, w, ref, compiled_dims="nk")
        torch.cuda.synchronize()
        assert _diff_bits(cand, ref) == 0, f"Qwen3.8 linear 0-ULP mismatch at ({n},{k}), M={seq_len}"

    full_x = (torch.randn((seq_len, 6144), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    full_w = (torch.randn((2560, 6144), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
    x_kview = full_x[:, 1536:3072]
    w_kview = full_w[:, 1536:3072]
    cand_kv = q38_linear.qwen38_bf16_linear_forward(x_kview, w_kview)
    ref_kv = torch.empty_like(cand_kv)
    deep_gemm.bf16_gemm_nt(x_kview, w_kview, ref_kv, compiled_dims="nk")
    torch.cuda.synchronize()
    assert _diff_bits(cand_kv, ref_kv) == 0, f"Qwen3.8 strided K-view 0-ULP mismatch at M={seq_len}"
    assert attn_calls == len(attn_shapes) + 1

    moe_shapes = ((320, 2560), (2560, 160))
    for n, k in moe_shapes:
        x = (torch.randn((seq_len, k), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        w = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
        cand = q38_moe.qwen38_moe_linear(x, w)
        ref = torch.empty_like(cand)
        deep_gemm.bf16_gemm_nt(x, w, ref, compiled_dims="nk")
        torch.cuda.synchronize()
        assert _diff_bits(cand, ref) == 0, f"Qwen3.8 moe_linear 0-ULP mismatch at ({n},{k}), M={seq_len}"
    assert moe_calls == len(moe_shapes)

    # PLE value_proj (2560, 2560) and TP4 lm_head shard (62080, 2560) stay on SM100 0-ULP routes across +1 lengths.
    x_ple = (torch.randn((seq_len, 2560), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    w_ple = (torch.randn((2560, 2560), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
    cand_ple = torch.empty((seq_len, 2560), dtype=torch.bfloat16, device=device)
    ref_ple = torch.empty_like(cand_ple)
    q38_linear_sm100.run_qwen38_ple_value_sm100_linear_into(x_ple, w_ple, cand_ple)
    deep_gemm.bf16_gemm_nt(x_ple, w_ple, ref_ple, compiled_dims="nk")
    torch.cuda.synchronize()
    assert _diff_bits(cand_ple, ref_ple) == 0, f"Qwen3.8 PLE value_proj 0-ULP mismatch at M={seq_len}"
    del w_ple, cand_ple, ref_ple

    w_tp4 = (torch.randn((62080, 2560), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)
    cand_tp4 = torch.empty((seq_len, 62080), dtype=torch.bfloat16, device=device)
    ref_tp4 = torch.empty_like(cand_tp4)
    q38_linear_sm100.run_qwen38_tp4_head_sm100_linear_into(x_ple, w_tp4, cand_tp4)
    deep_gemm.bf16_gemm_nt(x_ple, w_tp4, ref_tp4, compiled_dims="nk")
    torch.cuda.synchronize()
    assert _diff_bits(cand_tp4, ref_tp4) == 0, f"Qwen3.8 TP4 lm_head 0-ULP mismatch at M={seq_len}"
    del x_ple, w_tp4, cand_tp4, ref_tp4


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_qwen38_o_projection_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Qwen3.8 FSDP O-projection routes through CuTe SM100 2-CTA CLC (0 workspace) with 0-ULP oracle parity."""
    from invariant_kernel.kernels.qwen38 import (
        linear as q38_linear,
        o_projection_cute as o_proj_mod,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9700 + seq_len)
    x = (torch.randn((seq_len, 6144), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    w = (torch.randn((2560, 6144), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)

    orig_o_fwd = o_proj_mod.qwen38_o_projection_cute_forward
    orig_tree = q38_linear.qwen38_attention_tp4_tree
    orig_decode_pdl = o_proj_mod._run_batched_split4_pdl
    o_calls = 0

    def _spy_o_fwd(*args, **kwargs):
        nonlocal o_calls
        o_calls += 1
        return orig_o_fwd(*args, **kwargs)

    def _forbid_tree(*_args, **_kwargs):
        raise AssertionError(f"FSDP O-projection unexpectedly materialized TP4 tree at M={seq_len}")

    def _forbid_decode_pdl(*_args, **_kwargs):
        raise AssertionError(f"FSDP O-projection fell back to decode_pdl at M={seq_len} (>128)")

    monkeypatch.setattr(o_proj_mod, "qwen38_o_projection_cute_forward", _spy_o_fwd)
    monkeypatch.setattr(q38_linear, "qwen38_attention_tp4_tree", _forbid_tree)
    monkeypatch.setattr(o_proj_mod, "_run_batched_split4_pdl", _forbid_decode_pdl)

    cand = q38_linear.qwen38_fsdp_attention_output_projection(x, w)
    torch.cuda.synchronize()
    assert o_calls == 1
    assert torch.isfinite(cand).all()

    monkeypatch.setattr(q38_linear, "qwen38_attention_tp4_tree", orig_tree)
    monkeypatch.setattr(o_proj_mod, "_run_batched_split4_pdl", orig_decode_pdl)
    oracle_out, _ = q38_linear.qwen38_fsdp_attention_output_projection_oracle(x, w)
    torch.cuda.synchronize()
    assert _diff_bits(cand, oracle_out) == 0, f"Qwen3.8 O-projection 0-ULP mismatch at M={seq_len}"

    if seq_len <= 1025:
        ref_f32 = F.linear(x.float(), w.float())
        assert _cosine_f64(cand, ref_f32) > 0.9999
    if seq_len == 193:
        pdl_hits = 0

        def _spy_decode_pdl(*args, **kwargs):
            nonlocal pdl_hits
            pdl_hits += 1
            return orig_decode_pdl(*args, **kwargs)

        monkeypatch.setattr(o_proj_mod, "_run_batched_split4_pdl", _spy_decode_pdl)
        cand_17 = q38_linear.qwen38_fsdp_attention_output_projection(x[:17].contiguous(), w)
        torch.cuda.synchronize()
        assert pdl_hits == 1
        assert _diff_bits(cand_17, oracle_out[:17]) == 0


# ===========================================================================
# 5. GPU +1 route-assertion & parity tests: Gemma 4 on SM100
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _SWA_FWD_PLUS1_LENGTHS_TIERED)
def test_gemma4_swa_forward_plus1_fa4_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Gemma 4 SWA contiguous & paged prefill take SM100 FA4 (never canonical Triton) with 0-ULP parity."""
    from invariant_kernel.kernels.gemma4.swa import (
        fa4 as swa_fa4,
        fused as swa_fused,
        paged_fused as swa_paged_fused,
        triton as swa_triton,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9800 + seq_len)
    q_c = (torch.randn((1, 16, seq_len, 256), generator=gen, dtype=torch.float32) * (256 ** -0.5)).bfloat16().to(device)
    k_c = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    v_c = (torch.randn((1, 8, seq_len, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
    q_p = q_c[0].transpose(0, 1).contiguous()
    kp, vp, bt = _make_gemma4_swa_paged_kv(k_c, v_c, page_size=16, seed=seq_len)
    qsl = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=device)

    assert swa_fa4.can_use_fa4_contig(q_c, k_c, v_c, 1.0) is True
    assert swa_fa4.can_use_fa4_paged(q_p, kp, vp, seq_len, 1.0) is True

    orig_fa4_contig = swa_fa4.gemma4_swa_fa4_contiguous_forward
    orig_fa4_paged = swa_fa4.gemma4_swa_fa4_paged_forward
    contig_calls = 0
    paged_calls = 0

    def _spy_contig(*args, **kwargs):
        nonlocal contig_calls
        contig_calls += 1
        return orig_fa4_contig(*args, **kwargs)

    def _spy_paged(*args, **kwargs):
        nonlocal paged_calls
        paged_calls += 1
        return orig_fa4_paged(*args, **kwargs)

    def _forbid_paged_fallback(*_args, **_kwargs):
        raise AssertionError(f"Gemma 4 SWA paged prefill unexpectedly fell back to triton.py at N={seq_len}")

    monkeypatch.setattr(swa_fa4, "gemma4_swa_fa4_contiguous_forward", _spy_contig)
    monkeypatch.setattr(swa_fa4, "gemma4_swa_fa4_paged_forward", _spy_paged)
    monkeypatch.setattr(swa_fused, "_gemma4_swa_fused_canonical", _ForbiddenKernel("swa_fused_canonical"))
    monkeypatch.setattr(swa_paged_fused, "_gemma4_swa_paged_fused_canonical", _ForbiddenKernel("swa_paged_fused_canonical"))
    monkeypatch.setattr(swa_paged_fused, "gemma4_swa_paged_forward", _forbid_paged_fallback)

    out_c, lse_c, _ = swa_fused.gemma4_swa_contiguous_fused_forward(q_c, k_c, v_c, scale=1.0)
    out_p, lse_p, _ = swa_paged_fused.gemma4_swa_paged_fused_forward(
        q_p, kp, vp,
        query_start_loc=qsl, seq_lens=sl, block_table=bt,
        max_query_len=seq_len, max_seq_len=seq_len, scale=1.0,
    )
    out_oracle, lse_oracle, _ = swa_triton.gemma4_swa_contiguous_forward(q_c, k_c, v_c, scale=1.0)
    torch.cuda.synchronize()

    assert contig_calls == 1 and paged_calls == 1
    assert torch.isfinite(out_c).all() and torch.isfinite(lse_c).all()
    assert torch.isfinite(out_p).all() and torch.isfinite(lse_p).all()
    assert _diff_bits(out_c, out_oracle) == 0, f"Gemma 4 SWA FA4 contig O mismatch at N={seq_len}"
    assert _diff_bits(lse_c, lse_oracle) == 0, f"Gemma 4 SWA FA4 contig LSE mismatch at N={seq_len}"
    assert _diff_bits(out_p, out_oracle[0].transpose(0, 1)) == 0, f"Gemma 4 SWA FA4 paged O mismatch at N={seq_len}"
    assert _diff_bits(lse_p, lse_oracle[0].transpose(0, 1)) == 0, f"Gemma 4 SWA FA4 paged LSE mismatch at N={seq_len}"

    if seq_len <= 1025:
        idx = torch.arange(seq_len, device=device)
        valid = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) < 1024)
        mask = torch.where(valid[None, None], 0.0, float("-inf")).to(torch.float32)
        o_ref = F.scaled_dot_product_attention(
            q_c.float(), k_c.float().repeat_interleave(2, dim=1), v_c.float().repeat_interleave(2, dim=1),
            attn_mask=mask, is_causal=False, scale=1.0,
        )
        assert _cosine_f64(out_c, o_ref) > 0.9999


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "batch,kv_len,expected_route",
    _tier_cases(
        (
            (1, 193, "gluon_px_clean"),
            (8, 513, "gluon_px_clean"),
            (16, 1025, "cute_decode"),
            (32, 8193, "gluon_ws1_clean"),
            (64, 16385, "gluon_large_exact"),
            (96, 1025, "cute_persist"),
            (128, 513, "cute_persist"),
            (192, 193, "gluon_large_dyn"),
            (8, 35841, "cute_cluster"),
            (16, 35841, "cute_decode"),
        ),
        default=((32, 8193, "gluon_ws1_clean"), (16, 1025, "cute_decode")),
    ),
)
def test_gemma4_swa_paged_decode_plus1_route_and_parity(
    monkeypatch, batch: int, kv_len: int, expected_route: str
) -> None:
    """Gemma 4 SWA paged decode takes SM100 Gluon / CuTe decode_sm100 across all concurrency buckets at 0-ULP."""
    from invariant_kernel.kernels.gemma4.swa import triton as swa_triton

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(9900 + batch * 73 + kv_len)
    q = torch.randn((batch, 16, 256), generator=gen, device=device, dtype=torch.bfloat16) * (256 ** -0.5)
    k_c = torch.randn((batch, 8, kv_len, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    v_c = torch.randn((batch, 8, kv_len, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    kp, vp, bt = _make_gemma4_swa_paged_kv(k_c, v_c, page_size=16, seed=batch * 131 + kv_len)
    del k_c, v_c
    qsl = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    sl = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    ws = swa_triton.allocate_gemma4_swa_workspace(
        num_query_tokens=batch, max_query_len=1, max_seq_len=kv_len, device=device,
    )

    orig_producer = swa_triton._gemma4_swa_producer
    orig_reducer = swa_triton._gemma4_swa_row_reducer
    monkeypatch.setattr(swa_triton, "_gemma4_swa_producer", _ForbiddenKernel("swa_producer_fallback"))
    monkeypatch.setattr(swa_triton, "_gemma4_swa_row_reducer", _ForbiddenKernel("swa_reducer_fallback"))

    route_hits = 0
    if expected_route.startswith("gluon_"):
        attr = {
            "gluon_px_clean": "_dec_px_clean",
            "gluon_ws1_clean": "_dec_ws1_clean",
            "gluon_large_exact": "_dec_large_exact",
            "gluon_large_dyn": "_dec_large_dyn",
        }[expected_route]
        spy_kern = _SpyKernel(getattr(swa_triton, attr))
        monkeypatch.setattr(swa_triton, attr, spy_kern)
        out_fast, lse_fast, _ = swa_triton.gemma4_swa_paged_forward(
            q, kp, vp,
            query_start_loc=qsl, seq_lens=sl, block_table=bt,
            max_query_len=1, max_seq_len=kv_len, scale=1.0, workspace=ws,
        )
        route_hits = spy_kern.calls
    else:
        attr = {
            "cute_cluster": "_get_cute_swa_decode_cluster_fn",
            "cute_decode": "_get_cute_swa_decode_fn",
            "cute_persist": "_get_cute_swa_persist_fn",
        }[expected_route]
        orig_getter = getattr(swa_triton, attr)

        def _spy_getter(*args, **kwargs):
            fn = orig_getter(*args, **kwargs)
            assert fn is not None, f"{attr} returned None on SM100 at B={batch}, KV={kv_len}"

            def _wrapped(*f_args, **f_kwargs):
                nonlocal route_hits
                route_hits += 1
                return fn(*f_args, **f_kwargs)

            return _wrapped

        monkeypatch.setattr(swa_triton, attr, _spy_getter)
        out_fast, lse_fast, _ = swa_triton.gemma4_swa_paged_forward(
            q, kp, vp,
            query_start_loc=qsl, seq_lens=sl, block_table=bt,
            max_query_len=1, max_seq_len=kv_len, scale=1.0, workspace=ws,
        )

    torch.cuda.synchronize()
    assert route_hits == 1, f"Expected route {expected_route} hit == 1, got {route_hits} at B={batch}, KV={kv_len}"
    assert torch.isfinite(out_fast).all() and torch.isfinite(lse_fast).all()

    monkeypatch.setattr(swa_triton, "_gemma4_swa_producer", orig_producer)
    monkeypatch.setattr(swa_triton, "_gemma4_swa_row_reducer", orig_reducer)
    monkeypatch.setattr(swa_triton, "_can_use_paged_decode_tma", lambda _k, _v: False)
    out_oracle, lse_oracle, _ = swa_triton.gemma4_swa_paged_forward(
        q, kp, vp,
        query_start_loc=qsl, seq_lens=sl, block_table=bt,
        max_query_len=1, max_seq_len=kv_len, scale=1.0, workspace=ws,
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_fast, out_oracle) == 0, f"Gemma 4 SWA decode O mismatch at B={batch}, KV={kv_len}"
    assert _diff_bits(lse_fast, lse_oracle) == 0, f"Gemma 4 SWA decode LSE mismatch at B={batch}, KV={kv_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "batch,kv_len",
    _tier_cases(
        (
            (8, 8193),
            (16, 1025),
            (96, 1025),
            (8, 35841),
            (16, 35841),
        ),
        default=((8, 8193), (16, 1025)),
    ),
)
def test_gemma4_swa_paged_decode_plus1_cudagraph_zero_ulp(monkeypatch, batch: int, kv_len: int) -> None:
    """Changed-input CUDA Graph replay for Gemma 4 SWA paged decode (Gluon & CuTe) is 0-ULP exact."""
    from invariant_kernel.kernels.gemma4.swa import triton as swa_triton

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(10100 + batch * 53 + kv_len)
    q_buf = torch.randn((batch, 16, 256), generator=gen, device=device, dtype=torch.bfloat16) * (256 ** -0.5)
    k_c = torch.randn((batch, 8, kv_len, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    v_c = torch.randn((batch, 8, kv_len, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    kp_buf, vp_buf, bt_buf = _make_gemma4_swa_paged_kv(k_c, v_c, page_size=16, seed=batch * 17 + kv_len)
    del k_c, v_c
    qsl = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    sl_buf = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    ws = swa_triton.allocate_gemma4_swa_workspace(
        num_query_tokens=batch, max_query_len=1, max_seq_len=kv_len, device=device,
    )
    out_buf = torch.empty_like(q_buf)
    lse_buf = torch.empty((batch, 16), dtype=torch.float32, device=device)

    monkeypatch.setattr(swa_triton, "_gemma4_swa_producer", _ForbiddenKernel("swa_producer_fallback"))
    monkeypatch.setattr(swa_triton, "_gemma4_swa_row_reducer", _ForbiddenKernel("swa_reducer_fallback"))

    swa_triton.gemma4_swa_paged_forward(
        q_buf, kp_buf, vp_buf,
        query_start_loc=qsl, seq_lens=sl_buf, block_table=bt_buf,
        max_query_len=1, max_seq_len=kv_len, scale=1.0,
        workspace=ws, output=out_buf, lse=lse_buf,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        swa_triton.gemma4_swa_paged_forward(
            q_buf, kp_buf, vp_buf,
            query_start_loc=qsl, seq_lens=sl_buf, block_table=bt_buf,
            max_query_len=1, max_seq_len=kv_len, scale=1.0,
            workspace=ws, output=out_buf, lse=lse_buf,
        )

    alt_kv_len = kv_len - 17
    q_new = torch.randn((batch, 16, 256), generator=gen, device=device, dtype=torch.bfloat16) * (256 ** -0.5)
    k_c2 = torch.randn((batch, 8, alt_kv_len, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    v_c2 = torch.randn((batch, 8, alt_kv_len, 256), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    kp_new, vp_new, bt_new = _make_gemma4_swa_paged_kv(k_c2, v_c2, page_size=16, seed=batch * 29 + alt_kv_len)
    del k_c2, v_c2
    q_buf.copy_(q_new)
    kp_buf.fill_(float("nan"))
    vp_buf.fill_(float("nan"))
    kp_buf[: kp_new.shape[0]].copy_(kp_new)
    vp_buf[: vp_new.shape[0]].copy_(vp_new)
    bt_buf[:, : bt_new.shape[1]].copy_(bt_new)
    sl_buf.fill_(alt_kv_len)
    out_buf.fill_(float("nan"))
    lse_buf.fill_(float("nan"))

    graph.replay()
    torch.cuda.synchronize()

    out_eager, lse_eager, _ = swa_triton.gemma4_swa_paged_forward(
        q_buf, kp_buf, vp_buf,
        query_start_loc=qsl, seq_lens=sl_buf, block_table=bt_buf,
        max_query_len=1, max_seq_len=kv_len, scale=1.0, workspace=ws,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_buf).all() and torch.isfinite(lse_buf).all()
    assert _diff_bits(out_buf, out_eager) == 0, f"Gemma 4 SWA CUDA Graph O mismatch at B={batch}, KV={kv_len}->{alt_kv_len}"
    assert _diff_bits(lse_buf, lse_eager) == 0, f"Gemma 4 SWA CUDA Graph LSE mismatch at B={batch}, KV={kv_len}->{alt_kv_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_MOE_CUTOFF_2048_TIERED)
def test_gemma4_moe_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Gemma 4 GeGLU MoE routes calibrated prefill-fused / QuACK SM100 (no fixed fallback) with 0-ULP parity."""
    from invariant_kernel.kernels.gemma4.moe import moe as g4_moe

    assert g4_moe._HAS_QUACK_SM100, "QuACK SM100 must be installed on B200"

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(10200 + seq_len)
    e, k, h, inter = (
        g4_moe.GEMMA4_26B_MOE_NUM_EXPERTS,
        g4_moe.GEMMA4_26B_MOE_TOP_K,
        g4_moe.GEMMA4_26B_MOE_HIDDEN_SIZE,
        g4_moe.GEMMA4_26B_MOE_INTERMEDIATE_SIZE,
    )
    x = torch.randn((seq_len, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    w13 = torch.randn((e, 2 * inter, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((e, h, inter), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    ids = torch.randint(0, e, (seq_len, k), generator=gen, device=device, dtype=torch.int32)
    wts = torch.softmax(torch.randn((seq_len, k), generator=gen, device=device, dtype=torch.float32), dim=-1)

    orig_quack = g4_moe._quack_sm100_forward
    orig_prefill_fused = g4_moe._prefill_fused_forward
    quack_calls = 0
    fused_calls = 0

    def _spy_quack(*args, **kwargs):
        nonlocal quack_calls
        quack_calls += 1
        return orig_quack(*args, **kwargs)

    def _spy_fused(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return orig_prefill_fused(*args, **kwargs)

    def _forbid_fallback(label: str):
        def _fn(*_args, **_kwargs):
            raise AssertionError(f"Gemma 4 MoE unexpectedly fell back to {label} at M={seq_len}")
        return _fn

    monkeypatch.setattr(g4_moe, "_quack_sm100_forward", _spy_quack)
    monkeypatch.setattr(g4_moe, "_prefill_fused_forward", _spy_fused)
    monkeypatch.setattr(g4_moe, "_launch_configured_expert_gemm", _forbid_fallback("_launch_configured_expert_gemm"))
    if seq_len >= 2048:
        monkeypatch.setattr(
            g4_moe,
            "_complete_expert_forward_native_tiled_impl",
            _forbid_fallback("_complete_expert_forward_native_tiled_impl"),
        )

    out = g4_moe.gemma4_26b_a4b_complete_expert_forward(x, w13, w2, wts, ids)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    if seq_len < 2048:
        assert fused_calls == 1 and quack_calls == 0
        out_quack = orig_quack(x, w13, w2, wts, ids)
        torch.cuda.synchronize()
        assert _diff_bits(out, out_quack) == 0, f"Gemma 4 MoE fused-Triton vs QuACK 0-ULP mismatch at M={seq_len}"
        if seq_len == 193:
            ref_rows = []
            for r in range(16):
                acc = torch.zeros((h,), dtype=torch.float32, device=device)
                xr = x[r].float()
                for ki in range(k):
                    eid = int(ids[r, ki].item())
                    gu = F.linear(xr, w13[eid].float())
                    act = F.gelu(gu[:inter], approximate="tanh") * gu[inter:]
                    acc = acc + F.linear(act, w2[eid].float()) * float(wts[r, ki].item())
                ref_rows.append(acc)
            assert _cosine_f64(out[:16], torch.stack(ref_rows, dim=0)) > 0.999
    else:
        assert quack_calls == 1 and fused_calls == 0
        monkeypatch.undo()
        probe_idx = [0, 1, seq_len - 2, seq_len - 1]
        if seq_len > 16384:
            probe_idx.extend([16383, 16384])
        idx_t = torch.tensor(sorted(set(probe_idx)), device=device, dtype=torch.long)
        out_slice = g4_moe.gemma4_26b_a4b_complete_expert_forward(
            x[idx_t].contiguous(), w13, w2, wts[idx_t].contiguous(), ids[idx_t].contiguous(),
        )
        torch.cuda.synchronize()
        assert _diff_bits(out[idx_t], out_slice) == 0, f"Gemma 4 MoE +1 slice invariance mismatch at M={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _PLUS1_LENGTHS_TIERED)
def test_gemma4_linear_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Gemma 4 dense BF16 linear routes through SM100 dispatcher (never F.linear) at 0-ULP parity."""
    deep_gemm = pytest.importorskip("deep_gemm")
    from invariant_kernel.kernels.gemma4 import (
        linear as g4_linear,
        linear_sm100 as g4_linear_sm100,
    )

    device = torch.device("cuda")
    orig_sm100 = g4_linear_sm100.run_sm100_linear_into
    sm100_calls = 0

    def _spy_sm100(*args, **kwargs):
        nonlocal sm100_calls
        sm100_calls += 1
        return orig_sm100(*args, **kwargs)

    def _forbid_ref(*_args, **_kwargs):
        raise AssertionError(f"Gemma 4 linear unexpectedly fell back to PyTorch F.linear at M={seq_len}")

    monkeypatch.setattr(g4_linear, "_CACHED_RUN_SM100_LINEAR_INTO", None)
    monkeypatch.setattr(g4_linear_sm100, "run_sm100_linear_into", _spy_sm100)
    monkeypatch.setattr(g4_linear, "gemma4_26b_a4b_linear_reference", _forbid_ref)
    monkeypatch.setattr(g4_linear.F, "linear", _forbid_ref)

    shapes = ((4224, 2816), (2816, 4096), (1024, 2816), (2112, 2816), (2816, 2112))
    gen = torch.Generator(device="cpu").manual_seed(10300 + seq_len)
    for n, k in shapes:
        x = (torch.randn((seq_len, k), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(device)
        w = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
        cand = g4_linear.gemma4_26b_a4b_deepgemm_linear_forward(x, w)
        ref = torch.empty_like(cand)
        deep_gemm.bf16_gemm_nt(x, w, ref, compiled_dims="nk")
        cand_tail = g4_linear.gemma4_26b_a4b_deepgemm_linear_forward(x[-4:].contiguous(), w)
        torch.cuda.synchronize()
        assert _diff_bits(cand, ref) == 0, f"Gemma 4 linear 0-ULP mismatch at ({n},{k}), M={seq_len}"
        assert _diff_bits(cand[-4:], cand_tail) == 0, f"Gemma 4 linear slice mismatch at ({n},{k}), M={seq_len}"
    assert sm100_calls == 2 * len(shapes)


# ===========================================================================
# 6. GPU +1 route-assertion & parity tests: Inkling-2-Small on SM100
# ===========================================================================


def _make_inkling2_paged_kv(
    k_contig: torch.Tensor,
    v_contig: torch.Tensor,
    *,
    page_size: int = 64,
    seed: int = 0,
):
    """Pack [T, Hkv, D] K/V into randomized NHD pages with NaN-poisoned spare blocks."""
    device = k_contig.device
    kv_len, hkv, d = k_contig.shape
    pages_per_req = (kv_len + page_size - 1) // page_size
    total_pages = pages_per_req + 2
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    bt = perm[:pages_per_req].view(1, pages_per_req).contiguous().to(device)
    kp = torch.full((total_pages, page_size, hkv, d), float("nan"), device=device, dtype=torch.bfloat16)
    vp = torch.full_like(kp, float("nan"))
    for p in range(pages_per_req):
        pid = int(bt[0, p].item())
        start = p * page_size
        cnt = min(page_size, kv_len - start)
        vp[pid].fill_(1234.5)
        kp[pid, :cnt] = k_contig[start : start + cnt]
        vp[pid, :cnt] = v_contig[start : start + cnt]
    uk = torch.tensor([kv_len], dtype=torch.int32, device=device)
    return kp, vp, bt, uk


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "is_local,seq_len",
    _tier_cases(
        (
            (False, 193),
            (False, 513),
            (False, 1025),
            (False, 2049),
            (True, 193),
            (True, 513),
            (True, 1025),
            (True, 2049),
        ),
        default=((False, 193), (True, 1025)),
    ),
)
def test_inkling2_attention_plus1_route_and_parity(monkeypatch, is_local: bool, seq_len: int) -> None:
    """Inkling-2 Full & SWA attention execute SM100 kernels (no ref fallback) with 0-ULP P==D==F on +1."""
    from invariant_kernel.kernels.inkling2 import attention as ink_attn

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(11100 + (1000 if is_local else 0) + seq_len)
    hq, hkv, d = 6, 1, 128  # TP=8 GQA=6
    rel_extent = 1024
    q = (torch.randn((seq_len, hq, d), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    k = (torch.randn((seq_len, hkv, d), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    v = (torch.randn((seq_len, hkv, d), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    rel = (torch.randn((seq_len, hq, rel_extent), generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device)
    sinks = (torch.randn((seq_len, hq), generator=gen, dtype=torch.float32) * 0.1).bfloat16().to(device)
    gate = (torch.randn((seq_len, hq, d), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

    def _forbid_ref(*_args, **_kwargs):
        raise AssertionError(f"Inkling-2 attention fell back to reference at local={is_local}, N={seq_len}")

    monkeypatch.setattr(ink_attn, "inkling2_attention_reference", _forbid_ref)

    out_f, lse_f = ink_attn.inkling2_attention_forward_varlen(
        q, k, v, rel, sinks, gate,
        cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=seq_len,
        is_local=is_local, return_lse=True,
    )
    kp, vp, bt, uk = _make_inkling2_paged_kv(k, v, page_size=64, seed=seq_len + int(is_local))
    out_p, lse_p = ink_attn.inkling2_attention_forward_paged(
        q, kp, vp, rel, sinks, bt, uk, gate,
        cu_seqlens_q=cu, max_seqlen_q=seq_len,
        is_local=is_local, return_lse=True,
    )
    q_dec = q[-1:].contiguous()
    rel_dec = rel[-1:].contiguous()
    sinks_dec = sinks[-1:].contiguous()
    gate_dec = gate[-1:].contiguous()
    out_ds, lse_ds = ink_attn.inkling2_attention_decode_paged(
        q_dec, kp, vp, rel_dec, sinks_dec, bt, uk, gate_dec,
        is_local=is_local, return_lse=True, force_split=False,
    )
    out_dk, lse_dk = ink_attn.inkling2_attention_decode_paged(
        q_dec, kp, vp, rel_dec, sinks_dec, bt, uk, gate_dec,
        is_local=is_local, return_lse=True, force_split=True,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_f).all() and torch.isfinite(lse_f).all()
    assert _diff_bits(out_f, out_p) == 0, f"Inkling-2 P!=F O mismatch at local={is_local}, N={seq_len}"
    assert _diff_bits(lse_f, lse_p) == 0, f"Inkling-2 P!=F LSE mismatch at local={is_local}, N={seq_len}"
    assert _diff_bits(out_f[-1:], out_ds) == 0, f"Inkling-2 D_single!=F O mismatch at local={is_local}, N={seq_len}"
    assert _diff_bits(lse_f[-1:], lse_ds) == 0, f"Inkling-2 D_single!=F LSE mismatch at local={is_local}, N={seq_len}"
    assert _diff_bits(out_f[-1:], out_dk) == 0, f"Inkling-2 D_split!=F O mismatch at local={is_local}, N={seq_len}"
    assert _diff_bits(lse_f[-1:], lse_dk) == 0, f"Inkling-2 D_split!=F LSE mismatch at local={is_local}, N={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _tier_lengths((193, 513, 1025, 8193), (193, 1025)))
def test_inkling2_sconv_and_attn_res_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Inkling-2 static/dynamic ShortConv & Block AttnRes stay on SM100 fast paths with 0-ULP on +1."""
    from invariant_kernel.kernels.common.linear import sm100_core
    from invariant_kernel.kernels.inkling2 import attn_res, sconv

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(11200 + seq_len)

    def _forbid_ref(label: str):
        def _fn(*_args, **_kwargs):
            raise AssertionError(f"Inkling-2 {label} unexpectedly fell back to reference at N={seq_len}")
        return _fn

    orig_sm100_spec = sm100_core.run_sm100_spec_into
    tap_sm100_calls = 0

    def _spy_sm100_spec(*args, **kwargs):
        nonlocal tap_sm100_calls
        tap_sm100_calls += 1
        return orig_sm100_spec(*args, **kwargs)

    monkeypatch.setattr(sconv, "inkling2_static_sconv_reference", _forbid_ref("static_sconv"))
    monkeypatch.setattr(sconv, "inkling2_dynamic_sconv_reference", _forbid_ref("dynamic_sconv"))
    monkeypatch.setattr(sm100_core, "run_sm100_spec_into", _spy_sm100_spec)
    monkeypatch.setattr(attn_res, "inkling2_attn_res_reference", _forbid_ref("attn_res"))

    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

    # Static ShortConv (C=4608)
    x_s = (torch.randn((seq_len, 4608), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    w_s = (torch.randn((4608, 4), generator=gen, dtype=torch.float32) * 0.1).to(device)
    y_s = sconv.inkling2_static_sconv_varlen(x_s, w_s, cu_seqlens=cu)
    y_s_pre = sconv.inkling2_static_sconv_varlen(
        x_s[:17].contiguous(), w_s, cu_seqlens=torch.tensor([0, 17], dtype=torch.int32, device=device),
    )
    assert torch.isfinite(y_s).all()
    assert _diff_bits(y_s[:17], y_s_pre) == 0

    # Dynamic ShortConv with tap-proj (TP=8: 1 KV head = C=128, N=4; H_in=4608)
    x_d = (torch.randn((seq_len, 128), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    w_d_stat = (torch.randn((4, 128), generator=gen, dtype=torch.float32) * 0.1).to(device)
    w_proj = (torch.randn((4, 4608), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
    y_d = sconv.inkling2_dynamic_sconv_with_proj(x_d, x_s, w_d_stat, w_proj, cu_seqlens=cu)
    y_d_pre = sconv.inkling2_dynamic_sconv_with_proj(
        x_d[:17].contiguous(), x_s[:17].contiguous(), w_d_stat, w_proj,
        cu_seqlens=torch.tensor([0, 17], dtype=torch.int32, device=device),
    )
    assert tap_sm100_calls == 2, f"Dynamic ShortConv tap-proj must stay on sm100_core at N={seq_len}"
    assert torch.isfinite(y_d).all()
    assert _diff_bits(y_d[:17], y_d_pre) == 0

    # Block AttnRes (N=5 sources, Q=3 queries, H=4608)
    sources = [
        (torch.randn((seq_len, 4608), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
        for _ in range(5)
    ]
    queries = (torch.randn((3, 4608), generator=gen, dtype=torch.float32) * 0.05).to(device)
    nw = torch.ones((3, 4608), dtype=torch.bfloat16, device=device)
    ar_full = attn_res.inkling2_attn_res(sources, queries, nw)
    ar_tail = attn_res.inkling2_attn_res([s[-4:].contiguous() for s in sources], queries, nw)
    torch.cuda.synchronize()
    assert torch.isfinite(ar_full).all()
    assert _diff_bits(ar_full[:, -4:, :], ar_tail) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _tier_lengths((193, 513, 1025, 8193), (193, 1025)))
def test_inkling2_router_lm_head_and_linear_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Inkling-2 router, unpadded V=200,058 LM head, and N=48 sink_proj stay on SM100 CuTe/DeepGEMM at 0-ULP."""
    deep_gemm = pytest.importorskip("deep_gemm")
    from invariant_kernel.kernels.common.linear import fixed_matmul
    from invariant_kernel.kernels.inkling2 import router

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(11300 + seq_len)

    def _forbid_fixed(*_args, **_kwargs):
        raise AssertionError(f"Inkling-2 linear unexpectedly fell back to _fixed_matmul at M={seq_len}")

    monkeypatch.setattr(router, "_inkling2_router_logits_triton_kernel", _ForbiddenKernel("router_triton_fallback"))
    monkeypatch.setattr(fixed_matmul, "_fixed_matmul", _forbid_fixed)

    x = (torch.randn((seq_len, 4608), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)

    # 1. Router (384, 4608)
    w_r = (torch.randn((384, 4608), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)
    r_full = router.inkling2_router_logits(x, w_r)
    r_tail = router.inkling2_router_logits(x[-4:].contiguous(), w_r)
    assert torch.isfinite(r_full).all() and _diff_bits(r_full[-4:], r_tail) == 0

    # 2. Unpadded LM-Head (200058, 4608) == padded (201024, 4608)[:, :200058] on SM100 CuTe (never Triton)
    if seq_len <= 1025:
        w_unpad = (torch.randn((200_058, 4608), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)
        w_pad = torch.zeros((201_024, 4608), dtype=torch.bfloat16, device=device)
        w_pad[:200_058].copy_(w_unpad)
        lm_unpad = router.inkling2_router_logits(x, w_unpad)
        lm_pad = router.inkling2_router_logits(x, w_pad)[:, :200_058].contiguous()
        assert torch.isfinite(lm_unpad).all()
        assert _diff_bits(lm_unpad, lm_pad) == 0, f"Unpadded V=200058 != padded V=201024 at M={seq_len}"
        del w_unpad, w_pad, lm_unpad, lm_pad

    # 3. BF16 linear: sink_proj (48, 4608) and TP8 qkvr (1640, 4608) via DeepGEMM NT
    for n in (48, 1640):
        w_l = (torch.randn((n, 4608), generator=gen, dtype=torch.float32) * 0.05).bfloat16().to(device)
        cand = router.inkling2_bf16_linear(x, w_l)
        cand_tail = router.inkling2_bf16_linear(x[-4:].contiguous(), w_l)
        n_pad = ((n + 63) // 64) * 64
        w_ref = torch.zeros((n_pad, 4608), dtype=torch.bfloat16, device=device)
        w_ref[:n].copy_(w_l)
        ref = torch.empty((seq_len, n_pad), dtype=torch.bfloat16, device=device)
        deep_gemm.bf16_gemm_nt(x, w_ref, ref, compiled_dims="nk")
        torch.cuda.synchronize()
        assert _diff_bits(cand, ref[:, :n].contiguous()) == 0
        assert _diff_bits(cand[-4:], cand_tail) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("seq_len", _tier_lengths((193, 513, 1025, 2049), (193, 1025)))
def test_inkling2_moe_bf16_and_fp8_plus1_route_and_parity(monkeypatch, seq_len: int) -> None:
    """Inkling-2 non-pow2 E_local=48 SiTU MoE (BF16 & FP8 UE8M0) takes SM100 fast paths at 0-ULP on +1."""
    from invariant_kernel.kernels.common.moe import sm100_swiglu as moe_mod
    from invariant_kernel.kernels.inkling2 import moe as ink_moe

    assert moe_mod._HAS_QUACK_SM100, "QuACK SM100 must be installed on B200"

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(11400 + seq_len)
    geom = ink_moe.INKLING2_LOCAL_SM100_MOE  # 48E (non-pow2!), K=8, H=4608, I=2304, cutoff=256
    x = torch.randn((seq_len, geom.hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    w13 = torch.randn((geom.local_experts, 2 * geom.intermediate, geom.hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((geom.local_experts, geom.hidden, geom.intermediate), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    ids = torch.randint(0, geom.local_experts, (seq_len, geom.top_k), generator=gen, device=device, dtype=torch.int32)
    wts = torch.softmax(torch.randn((seq_len, geom.top_k), generator=gen, device=device, dtype=torch.float32), dim=-1)

    orig_quack = moe_mod._quack_sm100_forward_impl
    orig_triton = moe_mod._triton_small_m_forward
    quack_calls = 0
    triton_calls = 0

    def _spy_quack(*args, **kwargs):
        nonlocal quack_calls
        quack_calls += 1
        return orig_quack(*args, **kwargs)

    def _spy_triton(*args, **kwargs):
        nonlocal triton_calls
        triton_calls += 1
        return orig_triton(*args, **kwargs)

    monkeypatch.setattr(moe_mod, "_quack_sm100_forward_impl", _spy_quack)
    monkeypatch.setattr(moe_mod, "_triton_small_m_forward", _spy_triton)
    monkeypatch.setattr(moe_mod, "_w13_swiglu_direct_kernel", _ForbiddenKernel("swiglu_direct_naive"))

    out_bf16 = ink_moe.inkling2_moe_forward(x, w13, w2, wts, ids, fp8_w8a8=False)
    torch.cuda.synchronize()
    assert torch.isfinite(out_bf16).all()

    if seq_len < geom.quack_cutoff:
        assert triton_calls == 1 and quack_calls == 0
        out_quack = orig_quack(
            x, w13, w2, wts, ids, geom,
            expert_offset=0, out=torch.empty_like(x), return_state=False,
            ep_tree_leaves=0, shared_leaves=None,
            activation=ink_moe.W13_ACTIVATION_SITU,
            gate_softcap=ink_moe.INKLING2_GATE_SOFTCAP,
            up_softcap=ink_moe.INKLING2_UP_SOFTCAP,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out_bf16, out_quack) == 0, f"Inkling-2 BF16 MoE Triton!=QuACK at M={seq_len}"
    else:
        assert quack_calls == 1 and triton_calls == 0
        monkeypatch.setattr(moe_mod, "_triton_small_m_forward", orig_triton)
        idx_t = torch.tensor([0, 1, seq_len - 2, seq_len - 1], device=device, dtype=torch.long)
        out_slice = ink_moe.inkling2_moe_forward(
            x[idx_t].contiguous(), w13, w2, wts[idx_t].contiguous(), ids[idx_t].contiguous(),
            fp8_w8a8=False,
        )
        torch.cuda.synchronize()
        assert _diff_bits(out_bf16[idx_t], out_slice) == 0

    # FP8 W8A8 UE8M0 SiTU MoE +1 slice invariance
    (w13_fp8, w13_sc), (w2_fp8, w2_sc) = ink_moe.fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
    out_fp8 = ink_moe.inkling2_moe_forward(
        x, w13_fp8, w2_fp8, wts, ids,
        fp8_w8a8=True, use_ue8m0=True, gate_up_scale=w13_sc, down_scale=w2_sc,
    )
    idx_t = torch.tensor([0, 1, seq_len - 2, seq_len - 1], device=device, dtype=torch.long)
    out_fp8_slice = ink_moe.inkling2_moe_forward(
        x[idx_t].contiguous(), w13_fp8, w2_fp8, wts[idx_t].contiguous(), ids[idx_t].contiguous(),
        fp8_w8a8=True, use_ue8m0=True, gate_up_scale=w13_sc, down_scale=w2_sc,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_fp8).all()
    assert _diff_bits(out_fp8[idx_t], out_fp8_slice) == 0, f"Inkling-2 FP8 MoE +1 slice mismatch at M={seq_len}"


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_inkling2_vit_plus1_prime_grids_route_and_parity() -> None:
    """Inkling-2 Frozen ViT executes SM100 kernels on prime/non-128-aligned grids with 0-ULP packing parity."""
    from invariant_kernel.kernels.inkling2 import vision

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(11500)
    h, nh, hd, inter, proj_h, text_h = 1024, 16, 64, 4096, 4096, 512

    def _t(shape, scale=0.02):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).bfloat16().to(device)

    layer = vision.Inkling2VisionLayerWeights(
        ln_1_weight=torch.ones(h, dtype=torch.bfloat16, device=device),
        ln_1_bias=torch.zeros(h, dtype=torch.bfloat16, device=device),
        ln_2_weight=torch.ones(h, dtype=torch.bfloat16, device=device),
        ln_2_bias=torch.zeros(h, dtype=torch.bfloat16, device=device),
        out_weight=_t((h, h)),
        out_bias=_t((h,)),
        ls_1_gamma=torch.full((h,), 0.1, dtype=torch.bfloat16, device=device),
        fc1_weight=_t((inter, h)),
        fc1_bias=_t((inter,)),
        fc2_weight=_t((h, inter)),
        fc2_bias=_t((h,)),
        ls_2_gamma=torch.full((h,), 0.1, dtype=torch.bfloat16, device=device),
        qkv_weight=_t((3 * h, h)),
        qkv_bias=_t((3 * h,)),
    )
    weights = vision.Inkling2VisionWeights(
        patch_embed_weight=_t((h, 1200)),
        position_embedding=_t((32 * 32, h)),
        class_embedding=_t((h,)),
        cls_position_embedding=_t((h,)),
        ln_pre_weight=torch.ones(h, dtype=torch.bfloat16, device=device),
        ln_pre_bias=torch.zeros(h, dtype=torch.bfloat16, device=device),
        layers=(layer,),
        proj_in_weight=_t((proj_h, 4 * h)),
        proj_in_bias=None,
        proj_out_weight=_t((text_h, proj_h)),
        proj_out_bias=None,
        hidden_size=h,
        num_heads=nh,
        head_dim=hd,
    )

    prime_grids = [(1, 1, 1), (1, 3, 5), (1, 7, 11)]  # 4, 60, 308 patches (non-128 / prime)
    raw_imgs = [
        torch.randint(-1, 256, (gh * gw, 40, 40, 3), generator=gen, dtype=torch.int32).to(device=device, dtype=torch.bfloat16)
        for _, gh, gw in prime_grids
    ]
    singles = [
        vision.inkling2_vision_forward(img, [grid], weights, pixels_are_raw=True)
        for img, grid in zip(raw_imgs, prime_grids, strict=True)
    ]
    packed_raw = vision.inkling2_vision_forward(torch.cat(raw_imgs, dim=0), prime_grids, weights, pixels_are_raw=True)
    norm_px = vision.normalize_inkling2_pixels(torch.cat(raw_imgs, dim=0))
    packed_norm = vision.inkling2_vision_forward(norm_px, prime_grids, weights, pixels_are_raw=False)
    torch.cuda.synchronize()

    assert torch.isfinite(packed_raw).all()
    assert _diff_bits(packed_raw, torch.cat(singles, dim=0)) == 0
    assert _diff_bits(packed_raw, packed_norm) == 0
