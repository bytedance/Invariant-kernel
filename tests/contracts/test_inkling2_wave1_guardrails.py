# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Fast CPU anti-regression contracts distilled from the Inkling-2-Small Wave-1 SOL Push.

Runs strictly on CPU in < 1 second with zero skips under ``pytest --contract``:
1. Inkling-2 prefill TMEM column-0 anchor check (universal TMEM ``cute.recast_ptr``
   TS-MMA AST guardrail lives in ``tests/contracts/test_sm100_cute_ast_guardrails.py``).
2. Non-oversubscribing EP P2P + DeepGEMM SM budget invariant (``p2p_ctas + dg_sms <= sm_count``,
   even 2-CTA TPC cluster grids, no reintroduction of oversubscribing helpers) across
   ``EP in {2, 4, 8}`` and narrow/medium/wide ``row_bytes`` buckets, plus the wide-``I=2304``
   ``_compute_fc1_save_cap`` ``>= 2x`` skew-cliff guard preserving GLM-5.3 ``I=2048``.
3. ``Shard(d!=0)`` zero-``torch.cat`` (``CatArrayBatchedCopy``) guard in
   ``integrations/veomni/fp8_all_gather.py`` (``foreach_all_gather_copy_out`` &
   ``foreach_reduce``) with CPU ``0-ULP`` parity checks, plus ``blocks_stack`` caching guard
   in ``integrations/vllm/inkling2/modeling.py``.
4. Inkling-2 Wave-1 AOT precompile coverage contract in ``tools/precompile_kernels.py``
   (``precompile_inkling2_router_sm100``, ``_INKLING2_SM100_DISPATCH_BY_NK``,
   ``_INKLING2_VLLM_SM100_DISPATCH_BY_NK``, ``_get_sm100_ep_remote_leaf_reduce_k8_runner``,
   and ``N=1..9`` Block AttnRes warmup).
5. Decision 0011 zero-non-I/O-env-knob verification across all 12 Wave-1 modified modules.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _shared.repo_ast_cache import (
    REPO_ROOT,
    parse_ast_cached,
    read_text_cached,
)

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"

# ---------------------------------------------------------------------------
# 1. Inkling-2 prefill TMEM column-0 anchor check
#    (Universal TMEM cute.recast_ptr AST guard is enforced by
#    tests/contracts/test_sm100_cute_ast_guardrails.py.)
# ---------------------------------------------------------------------------


def test_inkling2_prefill_tmem_col0_anchor() -> None:
    """Verify Inkling-2 prefill kernels anchor S0 at TMEM col 0 and recast at offset 0."""
    attn_fwd_src = read_text_cached(KERNELS_ROOT / "inkling2" / "attention_cute_sm100.py")
    assert "cute.recast_ptr(tmem_ptr, dtype=BFloat16)" in attn_fwd_src
    assert "tS0 = cute.make_tensor(tmem_ptr, tStS128_l)" in attn_fwd_src
    assert "tS1 = cute.make_tensor(tmem_ptr + 128, tStS128_l)" in attn_fwd_src
    assert "tO0 = cute.make_tensor(tmem_ptr + 256, tOtO_l)" in attn_fwd_src
    assert "tO1 = cute.make_tensor(tmem_ptr + 384, tOtO_l)" in attn_fwd_src


# ---------------------------------------------------------------------------
# 2. EP P2P + DeepGEMM non-oversubscribing SM budget & I=2304 fc1 save cap
# ---------------------------------------------------------------------------


def test_ep_all2all_non_oversubscribing_p2p_and_deepgemm_sm_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce ``p2p_ctas + dg_sms <= sm_count`` across ``EP in {2, 4, 8}`` and all ``rb`` buckets."""
    from invariant_kernel.kernels.common.moe import ep_all2all

    ep_path = KERNELS_ROOT / "common" / "moe" / "ep_all2all.py"
    ep_src = read_text_cached(ep_path)
    assert "_compute_admitted_overlap_dg_sms" not in ep_src, (
        "Oversubscribing `_compute_admitted_overlap_dg_sms` (28+128=156 > 148 SMs) "
        "regressed +1.36 ms and must never be reintroduced"
    )

    cpu_dev = torch.device("cpu")
    rb_buckets = (32, 4608, 4736, 6144, 6656, 6672, 9216, 12272, 12288, 16384)
    for n_sms in (148, 132, 108):
        monkeypatch.setattr(ep_all2all, "_STREAM_CTA_LAYOUT_CACHE", {})
        monkeypatch.setattr(ep_all2all, "sm_count", lambda _d, _n=n_sms: _n)
        monkeypatch.setattr(ep_all2all, "is_sm100", lambda _d: True)
        for ep_size in (2, 4, 8):
            for rb in rb_buckets:
                k_ovl, loc_ovl, *_ = ep_all2all._compute_stream_cta_layout(
                    ep_size, cpu_dev, rb, overlap_mode=True
                )
                p2p_ctas = 2 * (ep_size - 1) * k_ovl + loc_ovl
                dg_sms = ep_all2all._compute_overlap_dg_sms(ep_size, cpu_dev, rb)
                assert loc_ovl >= 2 and loc_ovl % 2 == 0
                assert p2p_ctas >= 2 and p2p_ctas % 2 == 0
                assert dg_sms >= 32 and dg_sms % 2 == 0
                assert p2p_ctas + dg_sms <= n_sms, (
                    f"SM oversubscription detected: p2p_ctas({p2p_ctas}) + dg_sms({dg_sms}) "
                    f"> sm_count({n_sms}) for ep={ep_size}, rb={rb}"
                )

    # Pin exact calibrated 148-SM B200 splits (Wave-1 compact narrow/medium + GLM-5.3 wide contract).
    monkeypatch.setattr(ep_all2all, "_STREAM_CTA_LAYOUT_CACHE", {})
    monkeypatch.setattr(ep_all2all, "sm_count", lambda _d: 148)
    monkeypatch.setattr(ep_all2all, "is_sm100", lambda _d: True)
    expected_b200_splits = {
        (2, 4608): (34, 114),
        (4, 4608): (28, 120),
        (8, 4608): (30, 118),
        (4, 9216): (36, 112),
        (8, 9216): (32, 116),
        (8, 12288): (46, 102),
    }
    for (ep_size, rb), (exp_p2p, exp_dg) in expected_b200_splits.items():
        k_ovl, loc_ovl, *_ = ep_all2all._compute_stream_cta_layout(
            ep_size, cpu_dev, rb, overlap_mode=True
        )
        p2p_ctas = 2 * (ep_size - 1) * k_ovl + loc_ovl
        dg_sms = ep_all2all._compute_overlap_dg_sms(ep_size, cpu_dev, rb)
        assert (p2p_ctas, dg_sms) == (exp_p2p, exp_dg), (
            f"148-SM B200 split drifted for ep={ep_size}, rb={rb}: "
            f"got ({p2p_ctas}, {dg_sms}), expected ({exp_p2p}, {exp_dg})"
        )


def test_ep_all2all_fc1_save_cap_covers_2x_skew_for_wide_inter() -> None:
    """Guard ``_compute_fc1_save_cap`` against the ``I=2304`` 1.89x skew-recompute cliff."""
    from invariant_kernel.kernels.common.moe import ep_all2all

    # Inkling-2 (I=2304, row_bytes=9216, E_local=48): must cover >= 2.0x hot-rank skew across
    # EP=4/8 4-wave (655,360 slots/wave) and EP=2 1-wave (1,048,576 slots) without dropping fc1_saved.
    for ep_size, num_waves, wave_slots in (
        (8, 4, 655360),
        (4, 4, 655360),
        (2, 1, 1048576),
    ):
        cap = ep_all2all._compute_fc1_save_cap(
            wave_slots, local_experts=48, ep_size=ep_size, inter=2304, num_waves=num_waves
        )
        avg_local = (wave_slots + ep_size - 1) // ep_size
        need_2x = ep_all2all._fp8_padded_rows_bound(2 * avg_local, 48, 128)
        assert cap >= need_2x, (
            f"I=2304 fc1 save cap regressed below 2x skew cliff for EP={ep_size} "
            f"num_waves={num_waves}: cap={cap} < need_2x={need_2x}"
        )

    # GLM-5.3 (I=2048, row_bytes=8192, E_local=32): stays bounded by the 8.5 GiB / 2.0x contract.
    glm5_cap = ep_all2all._compute_fc1_save_cap(
        655360, local_experts=32, ep_size=8, inter=2048, num_waves=4
    )
    glm5_need_2x = ep_all2all._fp8_padded_rows_bound(2 * (655360 // 8), 32, 128)
    assert glm5_cap == glm5_need_2x, (
        f"GLM-5.3 I=2048 fc1 save cap drifted: got {glm5_cap}, expected {glm5_need_2x}"
    )


# ---------------------------------------------------------------------------
# 3. Shard(1) zero-torch.cat guard in fp8_all_gather.py & vLLM blocks_stack cache
# ---------------------------------------------------------------------------


def _find_function_node(tree: ast.AST, fn_name: str) -> ast.FunctionDef:
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name]
    assert matches, f"Function `{fn_name}` not found in AST"
    return matches[0]


def _count_torch_calls(node: ast.AST, attr: str) -> list[int]:
    lines: list[int] = []
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == attr
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "torch"
        ):
            lines.append(sub.lineno)
    return lines


def test_fp8_all_gather_shard_dim_zero_torch_cat_and_vllm_blocks_stack_cache() -> None:
    """Guard zero-temp ``complex128`` ``Shard(1)`` copies in ``fp8_all_gather.py`` and vLLM ``blocks_stack`` caching."""
    from invariant_kernel.integrations.veomni import fp8_all_gather

    ag_path = SRC_ROOT / "integrations" / "veomni" / "fp8_all_gather.py"
    ag_tree = parse_ast_cached(ag_path)

    # 1. _patched_foreach_all_gather_copy_out & _direct_ag_copy_out_tensor must have ZERO torch.cat
    #    / split_with_sizes_copy calls and must use 16B torch.complex128 direct strided copy.
    ag_copy_out_fn = _find_function_node(ag_tree, "_patched_foreach_all_gather_copy_out")
    assert not _count_torch_calls(ag_copy_out_fn, "cat"), (
        "_patched_foreach_all_gather_copy_out must not call torch.cat (CatArrayBatchedCopy regression)"
    )
    assert "split_with_sizes_copy" not in ast.unparse(ag_copy_out_fn), (
        "_patched_foreach_all_gather_copy_out must not allocate temp buffers via split_with_sizes_copy"
    )
    assert "_direct_ag_copy_out_tensor" in ast.unparse(ag_copy_out_fn)

    direct_ag_fn = _find_function_node(ag_tree, "_direct_ag_copy_out_tensor")
    assert not _count_torch_calls(direct_ag_fn, "cat")
    assert "torch.complex128" in ast.unparse(direct_ag_fn)

    # 2. _try_direct_rs_copy_in_shard_dim must have ZERO torch.cat, use torch.complex128, and run
    #    ahead of any fallback torch.cat inside foreach_reduce.
    direct_rs_fn = _find_function_node(ag_tree, "_try_direct_rs_copy_in_shard_dim")
    assert not _count_torch_calls(direct_rs_fn, "cat")
    assert "torch.complex128" in ast.unparse(direct_rs_fn)

    rs_patch_fn = _find_function_node(ag_tree, "_patched_foreach_reduce")
    rs_src = ast.unparse(rs_patch_fn)
    direct_rs_pos = rs_src.find("_try_direct_rs_copy_in_shard_dim(")
    fallback_cat_pos = rs_src.find("torch.cat(")
    assert direct_rs_pos != -1, "foreach_reduce must invoke _try_direct_rs_copy_in_shard_dim for Shard(d!=0)"
    if fallback_cat_pos != -1:
        assert direct_rs_pos < fallback_cat_pos, (
            "foreach_reduce must try zero-temp _try_direct_rs_copy_in_shard_dim before fallback torch.cat"
        )

    # 3. CPU 0-ULP behavioral parity for both Shard(1) and Shard(2) across 16B/8B/4B/1B alignments.
    world_size = 4
    for shard_dim, shape, dtype in (
        (1, (3, 8, 16), torch.bfloat16),   # 16B complex128 path (inner_bytes=64)
        (1, (2, 12, 6), torch.uint8),      # 1B/2B unaligned fallback path
        (2, (2, 3, 16), torch.bfloat16),   # Shard(2) 8B int64 path (inner_bytes=8)
    ):
        full_ref = torch.arange(int(torch.tensor(shape).prod()), dtype=torch.int64).remainder(127).to(dtype).view(shape)
        shards = torch.chunk(full_ref, world_size, dim=shard_dim)
        # Verify _direct_ag_copy_out_tensor matches torch.cat(shards, dim=shard_dim).
        ag_out = torch.stack([s.contiguous().view(-1) for s in shards], dim=0).contiguous()
        ag_out_u8 = ag_out.view(world_size, -1).view(torch.uint8)
        target = torch.empty_like(full_ref)
        fp8_all_gather._direct_ag_copy_out_tensor(
            ag_out_u8,
            byte_off=0,
            row_bytes=int(ag_out_u8.size(1)),
            target_tensor=target,
            elem_size=shards[0].size(),
            shard_dim=shard_dim,
            world_size=world_size,
        )
        assert torch.equal(target, full_ref), f"_direct_ag_copy_out_tensor mismatch for {shape} Shard({shard_dim})"

        # Verify _try_direct_rs_copy_in_shard_dim matches dim-0 stacked shard layout.
        rs_input = torch.empty((full_ref.numel(),), dtype=dtype)
        fake_fp = SimpleNamespace(fsdp_placement=SimpleNamespace(dim=shard_dim))
        ok = fp8_all_gather._try_direct_rs_copy_in_shard_dim([fake_fp], [full_ref], rs_input, world_size)
        assert ok is True
        expected_rs = torch.cat([s.contiguous().view(-1) for s in shards], dim=0)
        assert torch.equal(rs_input, expected_rs), (
            f"_try_direct_rs_copy_in_shard_dim mismatch for {shape} Shard({shard_dim})"
        )

    # 4. vLLM Inkling2InvariantModel.forward must cache blocks_stack inside `if is_boundary:`
    #    (at most 1 torch.stack call in forward, cutting 96 -> 7 per 48L forward).
    vllm_mod_path = SRC_ROOT / "integrations" / "vllm" / "inkling2" / "modeling.py"
    vllm_tree = parse_ast_cached(vllm_mod_path)
    model_cls = next(
        n for n in ast.walk(vllm_tree)
        if isinstance(n, ast.ClassDef) and n.name == "Inkling2InvariantModel"
    )
    fwd_fn = next(
        n for n in model_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    stack_lines = _count_torch_calls(fwd_fn, "stack")
    assert len(stack_lines) == 1, (
        f"Inkling2InvariantModel.forward must cache `blocks_stack` with exactly 1 `torch.stack` "
        f"inside `if is_boundary:` (found {len(stack_lines)} at lines {stack_lines})"
    )
    # Confirm that sole torch.stack sits inside an `if is_boundary:` branch and blocks_stack is cached.
    fwd_src = ast.unparse(fwd_fn)
    assert "blocks_stack" in fwd_src
    boundary_if_stack_lines: list[int] = []
    for sub in ast.walk(fwd_fn):
        if (
            isinstance(sub, ast.If)
            and isinstance(sub.test, ast.Name)
            and sub.test.id == "is_boundary"
        ):
            for stmt in sub.body:
                boundary_if_stack_lines.extend(_count_torch_calls(stmt, "stack"))
    assert stack_lines == boundary_if_stack_lines, (
        f"torch.stack at line(s) {stack_lines} must only run inside `if is_boundary:`"
    )


# ---------------------------------------------------------------------------
# 4. Inkling-2 Wave-1 AOT precompile coverage contract
# ---------------------------------------------------------------------------


def test_inkling2_wave1_aot_precompile_coverage() -> None:
    """Ensure ``tools/precompile_kernels.py`` wires all Wave-1 Inkling-2 SM100 CuTe AOT kernels."""
    precompile_path = REPO_ROOT / "tools" / "precompile_kernels.py"
    tree = parse_ast_cached(precompile_path)

    # 1. _precompile_inkling2_linear wires router AOT + both HF & vLLM SM100 dispatch tables.
    lin_fn = _find_function_node(tree, "_precompile_inkling2_linear")
    lin_src = ast.unparse(lin_fn)
    for sym in (
        "precompile_inkling2_router_sm100",
        "_INKLING2_SM100_DISPATCH_BY_NK",
        "_INKLING2_VLLM_SM100_DISPATCH_BY_NK",
    ):
        assert sym in lin_src, f"_precompile_inkling2_linear must wire `{sym}`"

    # 2. _precompile_inkling2_moe wires K=8 remote leaf reduce for both lpr in (1, 2).
    moe_fn = _find_function_node(tree, "_precompile_inkling2_moe")
    moe_src = ast.unparse(moe_fn)
    assert "_get_sm100_ep_remote_leaf_reduce_k8_runner" in moe_src, (
        "_precompile_inkling2_moe must warm `_get_sm100_ep_remote_leaf_reduce_k8_runner`"
    )
    assert "(1, 2)" in moe_src, (
        "_precompile_inkling2_moe must warm K=8 remote leaf reduce across lpr in (1, 2)"
    )

    # 3. _precompile_inkling2_norm_attn_res warms Block AttnRes across all N=1..9.
    ar_fn = _find_function_node(tree, "_precompile_inkling2_norm_attn_res")
    ar_src = ast.unparse(ar_fn)
    assert "range(1, 10)" in ar_src or "(1, 2, 3, 4, 5, 6, 7, 8, 9)" in ar_src, (
        "_precompile_inkling2_norm_attn_res must warm Block AttnRes across all N=1..9"
    )

    # 4. Verify the wired symbols actually exist in their owning modules (AST-only, CPU-safe).
    for rel_path, expected_sym in (
        ("src/invariant_kernel/kernels/inkling2/router.py", "precompile_inkling2_router_sm100"),
        ("src/invariant_kernel/integrations/transformers/inkling2/modeling.py", "_INKLING2_SM100_DISPATCH_BY_NK"),
        ("src/invariant_kernel/integrations/vllm/inkling2/attention.py", "_INKLING2_VLLM_SM100_DISPATCH_BY_NK"),
        ("src/invariant_kernel/kernels/common/moe/ep_all2all.py", "_get_sm100_ep_remote_leaf_reduce_k8_runner"),
    ):
        mod_src = read_text_cached(REPO_ROOT / rel_path)
        assert expected_sym in mod_src, f"Expected `{expected_sym}` in `{rel_path}`"


# ---------------------------------------------------------------------------
# 5. Decision 0011 zero non-I/O env-knob verification across Wave-1 modules
# ---------------------------------------------------------------------------

WAVE1_MODIFIED_SRC_MODULES: tuple[str, ...] = (
    "src/invariant_kernel/integrations/transformers/inkling2/modeling.py",
    "src/invariant_kernel/integrations/vllm/inkling2/attention.py",
    "src/invariant_kernel/integrations/vllm/inkling2/modeling.py",
    "src/invariant_kernel/kernels/inkling2/router.py",
    "src/invariant_kernel/integrations/veomni/fp8_all_gather.py",
    "src/invariant_kernel/integrations/veomni/fsdp2_cpu_offload_opt.py",
    "src/invariant_kernel/integrations/veomni/inkling2.py",
    "src/invariant_kernel/kernels/common/moe/ep_all2all.py",
    "src/invariant_kernel/kernels/inkling2/attention_bwd_cute_sm100.py",
    "src/invariant_kernel/kernels/inkling2/attention_cute_sm100.py",
    "src/invariant_kernel/kernels/inkling2/attn_res.py",
    "src/invariant_kernel/kernels/inkling2/sconv.py",
)

# Exact permitted I/O / upstream plugin env keys across Wave-1 integration modules (0 in kernels/).
_WAVE1_ALLOWED_ENV_KEYS_BY_REL: dict[str, frozenset[str]] = {
    "src/invariant_kernel/integrations/veomni/fsdp2_cpu_offload_opt.py": frozenset(
        {"XDG_CACHE_HOME"}
    ),
    "src/invariant_kernel/integrations/veomni/inkling2.py": frozenset(
        {"VLLM_BATCH_INVARIANT", "VLLM_PLUGINS"}
    ),
}


def test_inkling2_wave1_modules_zero_non_io_env_knobs() -> None:
    """Decision 0011 guard: zero non-I/O ``os.environ`` / ``os.getenv`` switches in Wave-1 modules."""
    violations: list[str] = []
    for rel in WAVE1_MODIFIED_SRC_MODULES:
        py_path = REPO_ROOT / rel
        assert py_path.is_file(), f"Missing Wave-1 module: {rel}"
        allowed = _WAVE1_ALLOWED_ENV_KEYS_BY_REL.get(rel, frozenset())
        tree = parse_ast_cached(py_path)
        for node in ast.walk(tree):
            key: str | None = None
            kind: str | None = None
            if isinstance(node, ast.Call):
                fn = node.func
                if (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Attribute)
                    and isinstance(fn.value.value, ast.Name)
                    and fn.value.value.id == "os"
                    and fn.value.attr == "environ"
                    and fn.attr in {"get", "pop", "setdefault"}
                ):
                    kind = f"os.environ.{fn.attr}"
                    key = (
                        node.args[0].value
                        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                        else ast.unparse(node.args[0]) if node.args else "<none>"
                    )
                elif (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "os"
                    and fn.attr == "getenv"
                ):
                    kind = "os.getenv"
                    key = (
                        node.args[0].value
                        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                        else ast.unparse(node.args[0]) if node.args else "<none>"
                    )
            elif isinstance(node, ast.Subscript):
                val = node.value
                if (
                    isinstance(val, ast.Attribute)
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "os"
                    and val.attr == "environ"
                ):
                    kind = "os.environ[]"
                    key = (
                        node.slice.value
                        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
                        else ast.unparse(node.slice)
                    )
            if kind is not None and key not in allowed:
                violations.append(f"{rel}:{node.lineno}: unauthorized {kind}({key!r})")

    assert not violations, (
        "Decision 0011 violation(s) in Inkling-2 Wave-1 modules:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )
