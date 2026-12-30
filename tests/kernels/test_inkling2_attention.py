# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for Inkling-2-Small 0-ULP Text Attention, Q/K/V/R Prologue, and Spec.

Covers:
- Pure-CPU frozen spec & config resolution contracts (`Inkling2ModelSpec`).
- Pure-CPU static hygiene, acyclicity, Decision 0011, `int64` addressing, and
  workspace sizing contracts.
- Pure-CPU Q/K/V/R prologue exact arithmetic (double-BF16-round `tau`, `n_floor=8192`,
  scaled/unscaled L2 clip, weightless V RMSNorm, direct unsheared `rel_logits`)
  plus `torch.autograd.gradcheck` in float64 on all four prologue operators.
- Pure-CPU attention Gate 2 semantic oracle parity (`inkling2_attention_reference`
  vs `inkling2_attention_semantic_oracle` across full causal and SWA, with/without
  gate, positive/negative sinks, packed multi-doc varlen, prefix-causal `past > 0`,
  shuffled paged KV, empty sequence edge case, and negative controls) plus
  `torch.autograd.gradcheck` in float64 verifying all six gradients
  `(dQ, dK, dV, d_rel_logits, d_sinks, d_gate)`.
- `@pytest.mark.gpu` + `@pytest.mark.sm100` tests verifying:
  - Prologue `0-ULP` `P == D == F` batch invariance and backward accuracy;
  - Attention Gate 1 bitwise `0-ULP` (`diff_bits == 0`) across `P == D == F`
    (contiguous varlen `F`, paged virtual-split `P`, chunked paged prefill,
    single-CTA decode `D_single`, explicit Split-KV + ordered merge `D_split`),
    `+1` lengths `{1, 7, 129, 513, 1025, 2049}`, lazy-rescale stress, TP=8
    (`6Q/1KV`) & TP=1 (`48Q/8KV`), local SWA `W=1024` & global full;
  - Attention Gate 2 fidelity against HF semantic oracle + negative control;
  - Atomic-free SM100 backward gradient accuracy on packed varlen SWA & full;
  - CUDA Graph capture + changed-input & dynamic `seqused_k` replay (`diff_bits == 0`).
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.inkling2 import (
    ATTN_RES_NORMALIZE_VALUES,
    CLIP_EPS,
    C_QK,
    C_REL,
    D,
    D_REL,
    FINAL_LOGIT_SOFTCAP,
    GQA,
    INKLING2_SMALL_SPEC,
    INKLING2_TIER_A_TINY_SPEC,
    INKLING2_TIER_B_6L_SPEC,
    INV_SOFTMAX_SCALE,
    KV_TILE,
    LAZY_RESCALE_LOG2,
    LN2,
    LOG2_E,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    REL_EXTENT,
    RMS_NORM_EPS,
    ROUTE_SCALE,
    R_GLOBAL,
    R_SWA,
    SOFTMAX_SCALE,
    UNPADDED_VOCAB_SIZE,
    VOCAB_SIZE,
    W_SWA,
    allocate_inkling2_decode_workspace,
    compute_log_scaling_tau,
    inkling2_attention,
    inkling2_attention_decode_paged,
    inkling2_attention_forward_paged,
    inkling2_attention_forward_varlen,
    inkling2_attention_prologue,
    inkling2_attention_reference,
    inkling2_attention_semantic_oracle,
    inkling2_decode_workspace_shapes,
    inkling2_k_l2_clip,
    inkling2_q_l2_clip,
    inkling2_r_rel_logits,
    inkling2_v_rms_norm,
    is_inkling2_config,
    resolve_inkling2_spec,
    select_inkling2_decode_splits,
)
from invariant_kernel.kernels.inkling2.attention import (
    inkling2_attention_backward,
    inkling2_dot16_otf_reference,
    precompile_inkling2_attention_bwd_cute,
    precompile_inkling2_attention_cute,
    write_kv_cache_paged_inkling2,
)
from invariant_kernel.kernels.inkling2.prologue import inkling2_r_l2_clip

REPO_ROOT = Path(__file__).resolve().parents[2]
INKLING2_KERNELS_DIR = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "inkling2"
OWNED_KERNEL_FILES = (
    INKLING2_KERNELS_DIR / "__init__.py",
    INKLING2_KERNELS_DIR / "spec.py",
    INKLING2_KERNELS_DIR / "prologue.py",
    INKLING2_KERNELS_DIR / "attention.py",
    INKLING2_KERNELS_DIR / "attention_cute_sm100.py",
    INKLING2_KERNELS_DIR / "attention_bwd_cute_sm100.py",
)


def _diff_bits_bf16(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == torch.float32 and b.dtype == torch.float32
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda", torch.cuda.current_device())


def _build_paged_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_size: int,
    *,
    shuffle: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack contiguous varlen K/V [T_k, HKV, D] into shuffled paged caches [P, page_size, HKV, D]."""
    device = k.device
    hkv, d = k.shape[1], k.shape[2]
    cu = cu_seqlens_k.tolist()
    batch = len(cu) - 1
    seq_lens = [cu[b + 1] - cu[b] for b in range(batch)]
    max_pages = max(1, max((sl + page_size - 1) // page_size for sl in seq_lens))
    # Allocate extra poison blocks filled with NaN/large values to catch OOB reads.
    total_pages = batch * max_pages + 4
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=g).tolist() if shuffle else list(range(total_pages))

    kv_cache = torch.full(
        (total_pages, 2, page_size, hkv, d),
        float("nan"),
        dtype=k.dtype,
        device=device,
    )
    key_cache, value_cache = kv_cache.unbind(1)  # Non-contiguous outer stride matching vLLM
    block_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=device)

    cursor = 0
    for b in range(batch):
        sl = seq_lens[b]
        n_pages = (sl + page_size - 1) // page_size
        for p in range(n_pages):
            phys = perm[cursor]
            cursor += 1
            block_table[b, p] = phys
            start = cu[b] + p * page_size
            n = min(page_size, sl - p * page_size)
            key_cache[phys, :n] = k[start : start + n]
            value_cache[phys, :n] = v[start : start + n]

    seqused_k = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    return key_cache, value_cache, block_table, seqused_k


# ============================================================================
# 1. Pure-CPU Spec & Static Hygiene Contracts
# ============================================================================


class TestInkling2SpecContract:
    def test_frozen_constants_match_spec(self) -> None:
        assert R_GLOBAL == 512
        assert R_SWA == 256
        assert KV_TILE == 64
        assert D == 128
        assert GQA == 6
        assert D_REL == 16
        assert REL_EXTENT == 1024
        assert W_SWA == 1024
        assert math.isclose(C_QK, 16.0 * math.sqrt(2.0), rel_tol=0.0, abs_tol=1e-12)
        assert C_REL == 8.0
        assert CLIP_EPS == 1.0e-6
        assert RMS_NORM_EPS == 1.0e-6
        assert LOG_SCALING_N_FLOOR == 8192
        assert LOG_SCALING_ALPHA == 0.1
        assert MLP_GATE_SOFTCAP == 4.0
        assert MLP_UP_SOFTCAP == 25.0
        assert ROUTE_SCALE == 8.0
        assert FINAL_LOGIT_SOFTCAP == 30.0
        assert UNPADDED_VOCAB_SIZE == 200058
        assert VOCAB_SIZE == 201024
        assert N_LAYERS_PER_ATTN_RES_BLOCK == 6
        assert ATTN_RES_NORMALIZE_VALUES is True
        assert math.isclose(SOFTMAX_SCALE, 128.0**-0.5, rel_tol=0.0, abs_tol=1e-15)
        assert math.isclose(INV_SOFTMAX_SCALE, math.sqrt(128.0), rel_tol=0.0, abs_tol=1e-14)
        assert math.isclose(LOG2_E, math.log2(math.e), rel_tol=0.0, abs_tol=1e-15)
        assert math.isclose(LN2, math.log(2.0), rel_tol=0.0, abs_tol=1e-15)
        assert LAZY_RESCALE_LOG2 == -8.0

    def test_small_and_tier_specs_geometry(self) -> None:
        spec = INKLING2_SMALL_SPEC
        assert spec.num_layers == 48
        assert spec.num_local_layers == 40
        assert spec.num_full_layers == 8
        assert spec.full_layer_ids == (5, 11, 17, 23, 29, 35, 41, 47)
        assert len(spec.local_layer_ids) == 40
        assert spec.attention.group_size == 6
        assert spec.attention.local_heads(1) == (48, 8)
        assert spec.attention.local_heads(8) == (6, 1)
        assert spec.attention.region_size_for_layer(0) == 256
        assert spec.attention.region_size_for_layer(5) == 512
        assert spec.attention.sliding_window_for_layer(0) == 1024
        assert spec.attention.sliding_window_for_layer(5) is None
        assert spec.attn_res.num_blocks_for_layers(48) == 9
        assert spec.has_logits_mup_width_multiplier is False

        tier_b = INKLING2_TIER_B_6L_SPEC
        assert tier_b.num_layers == 6
        assert tier_b.num_local_layers == 5
        assert tier_b.num_full_layers == 1
        assert tier_b.full_layer_ids == (5,)
        assert tier_b.attn_res.num_blocks_for_layers(6) == 2

        tier_a = INKLING2_TIER_A_TINY_SPEC
        assert tier_a.hidden_size == 512
        assert tier_a.attention.group_size == 6

    def test_config_resolution_and_fail_closed(self) -> None:
        cfg_48 = {
            "model_type": "inkling2",
            "architectures": ["Inkling2ForConditionalGeneration"],
            "text_config": {"model_type": "inkling2_text", "hidden_size": 4608, "num_hidden_layers": 48},
        }
        cfg_6 = {
            "model_type": "inkling2",
            "text_config": {"model_type": "inkling2_text", "hidden_size": 4608, "num_hidden_layers": 6},
        }
        cfg_tiny = {
            "model_type": "inkling2_text",
            "hidden_size": 512,
            "num_hidden_layers": 6,
        }
        assert is_inkling2_config(cfg_48)
        assert resolve_inkling2_spec(cfg_48) is INKLING2_SMALL_SPEC
        assert resolve_inkling2_spec(cfg_6) is INKLING2_TIER_B_6L_SPEC
        assert resolve_inkling2_spec(cfg_tiny) is INKLING2_TIER_A_TINY_SPEC

        assert not is_inkling2_config({"model_type": "qwen3_5", "hidden_size": 4608})
        with pytest.raises(ValueError, match="not an Inkling-2"):
            resolve_inkling2_spec({"model_type": "qwen3_5", "hidden_size": 4608})
        with pytest.raises(ValueError, match="Unsupported Inkling-2 geometry"):
            resolve_inkling2_spec({"model_type": "inkling2", "text_config": {"hidden_size": 9999}})


class TestInkling2AttentionHygieneContract:
    def test_spec_is_pure_stdlib_leaf(self) -> None:
        tree = ast.parse((INKLING2_KERNELS_DIR / "spec.py").read_text())
        forbidden = {"torch", "triton", "cutlass", "transformers", "vllm", "verl", "veomni"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden

    def test_acyclic_imports_no_env_knobs_and_cuda_hygiene(self) -> None:
        forbidden_pkgs = ("gemma4", "glm5", "qwen35", "qwen38", "gdn", "integrations")
        for path in OWNED_KERNEL_FILES:
            text = path.read_text()
            assert "os.environ" not in text, f"Decision 0011 violation in {path.name}"
            assert "os.getenv" not in text, f"Decision 0011 violation in {path.name}"
            assert 'torch.device("cuda")' not in text and "torch.device('cuda')" not in text
            assert "torch.cuda.current_stream()" not in text

            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_pkgs:
                            assert f".{bad}" not in alias.name
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden_pkgs:
                        assert bad not in mod.split(".")

    def test_int64_indexing_and_workspace_sizing_through_320k(self) -> None:
        for path in (INKLING2_KERNELS_DIR / "prologue.py", INKLING2_KERNELS_DIR / "attention.py"):
            text = path.read_text()
            assert "tl.int64" in text

        # SWA workspace slots stay bounded (<= 6) even at 320K context.
        po_swa, pl_swa = inkling2_decode_workspace_shapes(
            total_q=64, num_heads=6, max_kv_len=327_680, is_local=True, max_seqlen_q=1
        )
        assert po_swa == (64, 6, 5, 128)
        assert pl_swa == (64, 6, 5)

        po_swa10, _ = inkling2_decode_workspace_shapes(
            total_q=64, num_heads=6, max_kv_len=327_680, is_local=True, max_seqlen_q=10
        )
        assert po_swa10[2] == 6

        # Global workspace slots scale cleanly with R_GLOBAL=512.
        po_glob, _ = inkling2_decode_workspace_shapes(
            total_q=1, num_heads=6, max_kv_len=16_384, is_local=False
        )
        assert po_glob == (1, 6, 32, 128)

        nc = select_inkling2_decode_splits(
            1, 1, 32, device=torch.device("cpu"), sm_count=128
        )
        assert nc == 32
        nc_large = select_inkling2_decode_splits(
            256, 8, 32, device=torch.device("cpu"), sm_count=128
        )
        assert nc_large == 1

    def test_empty_tile_acc_guard_and_cuda_device_hygiene(self) -> None:
        attn_src = (INKLING2_KERNELS_DIR / "attention.py").read_text()
        assert "acc_r = tl.where(\n                    tile_empty[:, None]," in attn_src
        tree = ast.parse(attn_src)
        launches_outside: list[tuple[int, str]] = []

        def _visit(node: ast.AST, in_cuda_device: bool) -> None:
            next_in = in_cuda_device
            if isinstance(node, ast.With):
                for item in node.items:
                    ctx = item.context_expr
                    if (
                        isinstance(ctx, ast.Call)
                        and isinstance(ctx.func, ast.Attribute)
                        and ctx.func.attr == "device"
                    ):
                        next_in = True
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id.endswith("_kernel")
                and not in_cuda_device
            ):
                launches_outside.append((node.lineno, node.func.value.id))
            for child in ast.iter_child_nodes(node):
                _visit(child, next_in)

        _visit(tree, False)
        assert not launches_outside, f"attention.py has kernel launches outside torch.cuda.device: {launches_outside}"

    @pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("page_size", [16, 64, 256])
    def test_write_kv_cache_paged_cpu_and_neg_slots(
        self, slot_dtype: torch.dtype, page_size: int
    ) -> None:
        torch.manual_seed(17)
        num_tokens, hkv, head_dim, num_blocks = 9, 4, 128, 6
        # Non-contiguous fused QKVR-like slices for k/v.
        fused = torch.randn(num_tokens, hkv * head_dim * 3, dtype=torch.bfloat16)
        k = fused[:, : hkv * head_dim].view(num_tokens, hkv, head_dim)
        v = fused[:, hkv * head_dim : 2 * hkv * head_dim].view(num_tokens, hkv, head_dim)
        assert not k.is_contiguous() and not v.is_contiguous()

        # Non-contiguous vLLM [B, 2, page_size, HKV, D] unbind layout poisoned with sentinel.
        kv_cache = torch.full((num_blocks, 2, page_size, hkv, head_dim), -7.5, dtype=torch.bfloat16)
        k_cache, v_cache = kv_cache.unbind(1)
        slots_raw = [5 * page_size + 3, -1, 0, 2 * page_size + (page_size - 1), -1, page_size + 2, 4 * page_size, 3 * page_size + 1, -1, 99, 100]
        slot_mapping = torch.tensor(slots_raw, dtype=slot_dtype)

        write_kv_cache_paged_inkling2(k, v, k_cache, v_cache, slot_mapping)

        touched: set[tuple[int, int]] = set()
        for t in range(num_tokens):
            slot = slots_raw[t]
            if slot < 0:
                continue
            blk, off = divmod(slot, page_size)
            touched.add((blk, off))
            assert _diff_bits_bf16(k_cache[blk, off], k[t]) == 0
            assert _diff_bits_bf16(v_cache[blk, off], v[t]) == 0

        for blk in range(num_blocks):
            for off in range(page_size):
                if (blk, off) not in touched:
                    assert torch.all(k_cache[blk, off] == -7.5)
                    assert torch.all(v_cache[blk, off] == -7.5)

        # Zero-token call is a safe no-op.
        write_kv_cache_paged_inkling2(
            k[:0], v[:0], k_cache, v_cache, torch.empty(0, dtype=slot_dtype)
        )

    def test_cute_sm100_module_hygiene_and_aot_contract(self) -> None:
        # Inline-PTX math primitives must never be re-defined outside common/cute_ptx_math.py.
        forbidden_defs = {
            "_add_rn",
            "_sub_rn",
            "_mul_rn",
            "_fma_rn",
            "_div_full",
            "_div_approx",
            "_ex2_ftz",
            "_ex2_noftz",
            "_lg2_ftz",
            "_cvt_bf16_rn",
            "_rcp_rn",
            "_nv_log2f",
            "_nv_logf",
        }
        assert callable(precompile_inkling2_attention_cute)
        assert callable(precompile_inkling2_attention_bwd_cute)

        for fname in ("attention_cute_sm100.py", "attention_bwd_cute_sm100.py"):
            cute_path = INKLING2_KERNELS_DIR / fname
            src = cute_path.read_text()
            assert "load_or_compile_cute_aot" in src
            assert 'cuda_arch="sm_100a"' not in src
            assert "enable_tvm_ffi=True" in src
            assert "use_tvm_ffi_env_stream=True" in src
            assert "Int64(" in src
            if fname == "attention_bwd_cute_sm100.py":
                assert "make_fake_compact_tensor(" not in src, (
                    "2D+ fake tensors must use explicit row-major stride via make_fake_tensor"
                )
                assert "setmaxregister_" not in src, (
                    "256T 2-WG backward uses native 256 launch regs without setmaxregister"
                )

            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    assert node.name not in forbidden_defs, f"Duplicate PTX helper {node.name}"
                    if node.name.startswith("launch_inkling2_cute_"):
                        top_stmts = [ast.unparse(s) for s in node.body[:3]]
                        assert any("torch.cuda.set_device" in s for s in top_stmts), (
                            f"{fname}:{node.name} missing top-level torch.cuda.set_device guard"
                        )

        from invariant_kernel.kernels.inkling2 import attention_bwd_cute_sm100 as bwd_mod
        from invariant_kernel.kernels.inkling2 import attention_cute_sm100 as cute_mod

        assert cute_mod._SUPPORTED_PAGE_SIZES == frozenset({16, 32, 64, 128, 256})
        default_page_sizes = inspect.signature(
            cute_mod.precompile_inkling2_attention_cute
        ).parameters["page_sizes"].default
        assert 256 in default_page_sizes

        if cute_mod._HAS_CUTE_SM100:
            dec_128 = cute_mod.Inkling2DecodeSm100(page_size=128)
            assert (dec_128.tiles_per_page, dec_128.page_tile_shift, dec_128.page_tile_mask) == (2, 1, 1)
            dec_256 = cute_mod.Inkling2DecodeSm100(page_size=256)
            assert (dec_256.tiles_per_page, dec_256.page_tile_shift, dec_256.page_tile_mask) == (4, 2, 3)
            pref_128 = cute_mod.Inkling2PrefillSm100(is_paged=True, page_size=128)
            assert (pref_128.tiles_per_page, pref_128.page_tile_shift, pref_128.page_tile_mask) == (2, 1, 1)
            pref_256 = cute_mod.Inkling2PrefillSm100(is_paged=True, page_size=256)
            assert (pref_256.tiles_per_page, pref_256.page_tile_shift, pref_256.page_tile_mask) == (4, 2, 3)

            with pytest.raises(ValueError, match="gqa"):
                cute_mod.Inkling2DecodeSm100(gqa=9)
            with pytest.raises(ValueError, match="page_size"):
                cute_mod.Inkling2DecodeSm100(page_size=7)
            with pytest.raises(ValueError, match="page_size"):
                cute_mod.Inkling2DecodeSm100(page_size=512)
            with pytest.raises(ValueError, match="region_size"):
                cute_mod.Inkling2DecodeSm100(region_size=32)
            with pytest.raises(ValueError, match="variant"):
                cute_mod.Inkling2DecodeSm100(variant=0)
            with pytest.raises(ValueError, match="page_size"):
                cute_mod.Inkling2PrefillSm100(is_paged=True, page_size=7)
            with pytest.raises(ValueError, match="page_size"):
                cute_mod.Inkling2PrefillSm100(is_paged=True, page_size=512)
            assert not hasattr(bwd_mod, "Inkling2BwdDQSm100")
            assert not hasattr(bwd_mod, "Inkling2BwdDKVSm100")
            assert hasattr(bwd_mod, "Inkling2BwdDQOtfSm100")
            assert hasattr(bwd_mod, "Inkling2BwdDKVOtfSm100")
            assert hasattr(bwd_mod, "Inkling2DRelProjReduceSm100")

    def test_vllm_backend_page_size_256_and_sm100_fail_closed_contract(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.integrations.vllm.inkling2.attention import (
            Inkling2InvariantAttentionBackend,
            _assert_sm100_cute_paged_eligible,
        )
        from invariant_kernel.kernels.common import arch as arch_mod
        from invariant_kernel.kernels.inkling2 import attention_cute_sm100 as cute_mod

        assert Inkling2InvariantAttentionBackend.get_supported_kernel_block_sizes() == [
            16,
            32,
            64,
            128,
            256,
        ]

        # CPU tensor never triggers SM100 fail-closed guard.
        q_cpu = torch.empty((1, 6, D), dtype=torch.bfloat16)
        kc_cpu = torch.empty((1, 512, 1, D), dtype=torch.bfloat16)
        rel_cpu = torch.empty((1, 6, REL_EXTENT), dtype=torch.bfloat16)
        sinks_cpu = torch.empty((1, 6), dtype=torch.bfloat16)
        gate_cpu = torch.empty((1, 6, D), dtype=torch.bfloat16)
        _assert_sm100_cute_paged_eligible(
            q_cpu,
            kc_cpu,
            kc_cpu,
            rel_cpu,
            sinks_cpu,
            gate_cpu,
            layer_name="model.layers.0.attn",
            region_size=R_SWA,
            window_size=W_SWA,
            is_local=True,
        )

        # Simulated SM100 CUDA tensor fails closed when CuTe paged eligibility returns False.
        fake_cuda_q = SimpleNamespace(
            is_cuda=True,
            device=torch.device("cpu"),
            shape=(1, 6, D),
            dtype=torch.bfloat16,
        )
        with monkeypatch.context() as mp:
            mp.setattr(arch_mod, "is_sm100", lambda _dev=None: True)
            mp.setattr(cute_mod, "can_use_inkling2_cute_paged", lambda *a, **kw: False)
            with pytest.raises(RuntimeError, match="refuses silent Triton fallback"):
                _assert_sm100_cute_paged_eligible(
                    fake_cuda_q,  # type: ignore[arg-type]
                    kc_cpu,
                    kc_cpu,
                    rel_cpu,
                    sinks_cpu,
                    gate_cpu,
                    layer_name="model.layers.0.attn",
                    region_size=R_SWA,
                    window_size=W_SWA,
                    is_local=True,
                )

            # Eligible inputs pass cleanly on SM100.
            mp.setattr(cute_mod, "can_use_inkling2_cute_paged", lambda *a, **kw: True)
            _assert_sm100_cute_paged_eligible(
                fake_cuda_q,  # type: ignore[arg-type]
                kc_cpu,
                kc_cpu,
                rel_cpu,
                sinks_cpu,
                gate_cpu,
                layer_name="model.layers.0.attn",
                region_size=R_SWA,
                window_size=W_SWA,
                is_local=True,
            )

            # Non-SM100 CUDA devices are allowed to fall back without raising.
            mp.setattr(arch_mod, "is_sm100", lambda _dev=None: False)
            mp.setattr(cute_mod, "can_use_inkling2_cute_paged", lambda *a, **kw: False)
            _assert_sm100_cute_paged_eligible(
                fake_cuda_q,  # type: ignore[arg-type]
                kc_cpu,
                kc_cpu,
                rel_cpu,
                sinks_cpu,
                gate_cpu,
                layer_name="model.layers.0.attn",
                region_size=R_SWA,
                window_size=W_SWA,
                is_local=True,
            )


# ============================================================================
# 2. Pure-CPU Prologue Tests & Float64 Gradcheck
# ============================================================================


class TestInkling2PrologueCPU:
    def test_compute_log_scaling_tau_values(self) -> None:
        pos = torch.tensor([0, 100, 8190, 8191, 8192, 16383, 131071, 327679], dtype=torch.int64)
        tau = compute_log_scaling_tau(pos)
        assert tau.dtype == torch.float32
        # Positions < 8191 clamp ratio to 1.0 -> tau == 1.0 exactly.
        assert torch.equal(tau[:4], torch.ones(4, dtype=torch.float32))
        expected = 1.0 + 0.1 * torch.log((pos[4:].float() + 1.0) / 8192.0)
        assert torch.allclose(tau[4:], expected, atol=1e-6, rtol=1e-6)

    def test_prologue_forward_matches_hf_formulas_and_strided_views(self) -> None:
        torch.manual_seed(0)
        t, hq, hkv, d, d_rel, e_rel = 7, 6, 1, 128, 16, 64
        # Simulate non-contiguous sliced views from a fused qkvr buffer.
        fused = torch.randn(t, hq * d + hkv * d * 2 + hq * d_rel, dtype=torch.bfloat16) * 6.0
        q = fused[:, : hq * d].view(t, hq, d)
        k = fused[:, hq * d : hq * d + hkv * d].view(t, hkv, d)
        v = fused[:, hq * d + hkv * d : hq * d + 2 * hkv * d].view(t, hkv, d)
        r = fused[:, hq * d + 2 * hkv * d :].view(t, hq, d_rel)
        # Include an exact zero row to verify zero-norm stability.
        q[0].zero_()
        k[0].zero_()
        r[0].zero_()

        q_scale = (torch.randn(hq, d, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()
        r_scale = (torch.randn(hq, d_rel, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()
        rel_proj = (torch.randn(d_rel, e_rel, dtype=torch.bfloat16) * 0.2).contiguous()
        positions = torch.tensor([0, 100, 8191, 8192, 16384, 32768, 65536], dtype=torch.int64)

        q_out, k_out, v_out, rel_out, tau = inkling2_attention_prologue(
            q, k, v, r, q_scale, r_scale, rel_proj, positions, is_full_layer=True
        )
        assert tau is not None and tau.shape == (t,)
        assert q_out.shape == (t, hq, d) and q_out.dtype == torch.bfloat16
        assert k_out.shape == (t, hkv, d) and k_out.dtype == torch.bfloat16
        assert v_out.shape == (t, hkv, d) and v_out.dtype == torch.bfloat16
        assert rel_out.shape == (t, hq, e_rel) and rel_out.dtype == torch.bfloat16
        assert not any(x.isnan().any().item() for x in (q_out, k_out, v_out, rel_out))

        # Check double-BF16-round on Q: bf16(bf16(q_clipped) * tau).
        qx = q.float() * q_scale.float()
        qn = torch.linalg.vector_norm(qx, dim=-1, keepdim=True)
        q_clip = (qx * (C_QK / (qn + CLIP_EPS)).clamp(max=1.0)).bfloat16()
        q_ref = (q_clip.float() * tau[:, None, None]).bfloat16()
        assert _diff_bits_bf16(q_out, q_ref) == 0

        # Check local layer ignores tau.
        q_loc, _, _, _, tau_loc = inkling2_attention_prologue(
            q, k, v, r, q_scale, r_scale, rel_proj, positions, is_full_layer=False
        )
        assert tau_loc is None
        assert _diff_bits_bf16(q_loc, q_clip) == 0

    def test_prologue_gradcheck_float64(self) -> None:
        torch.manual_seed(42)
        t, hq, hkv, d, d_rel, e_rel = 4, 3, 1, 8, 4, 6
        # Mix large norms (clipped) and small norms (unclipped).
        q = (torch.randn(t, hq, d, dtype=torch.float64) * torch.tensor([0.2, 8.0, 0.3, 12.0])[:, None, None]).requires_grad_(True)
        q_scale = (torch.randn(hq, d, dtype=torch.float64) * 0.5 + 1.0).requires_grad_(True)
        tau = compute_log_scaling_tau(torch.tensor([0, 8192, 16384, 65536])).double()
        k = (torch.randn(t, hkv, d, dtype=torch.float64) * torch.tensor([0.2, 10.0, 0.1, 15.0])[:, None, None]).requires_grad_(True)
        v = torch.randn(t, hkv, d, dtype=torch.float64, requires_grad=True)
        r = (torch.randn(t, hq, d_rel, dtype=torch.float64) * torch.tensor([0.2, 6.0, 0.2, 8.0])[:, None, None]).requires_grad_(True)
        r_scale = (torch.randn(hq, d_rel, dtype=torch.float64) * 0.5 + 1.0).requires_grad_(True)
        rel_proj = (torch.randn(d_rel, e_rel, dtype=torch.float64) * 0.3).requires_grad_(True)

        assert torch.autograd.gradcheck(
            lambda x, s: inkling2_q_l2_clip(x, s, tau=tau, threshold=3.0),
            (q, q_scale),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda x: inkling2_k_l2_clip(x, threshold=3.0),
            (k,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda x: inkling2_v_rms_norm(x),
            (v,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda x, s, p: inkling2_r_rel_logits(x, s, p, tau=tau, threshold=2.0),
            (r, r_scale, rel_proj),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    def test_otf_r_eff_prologue_and_dot16_cpu_parity(self) -> None:
        torch.manual_seed(31)
        t, hq, hkv, d, e_rel = 11, 6, 1, 16, 32
        q = torch.randn(t, hq, d, dtype=torch.bfloat16) * 1.5
        k = torch.randn(t, hkv, d, dtype=torch.bfloat16) * 1.5
        v = torch.randn(t, hkv, d, dtype=torch.bfloat16) * 1.0
        r = torch.randn(t, hq, D_REL, dtype=torch.bfloat16) * 3.0
        q_scale = torch.randn(hq, d, dtype=torch.bfloat16) * 0.4 + 1.0
        r_scale = torch.randn(hq, D_REL, dtype=torch.bfloat16) * 0.4 + 1.0
        rel_proj = torch.randn(D_REL, e_rel, dtype=torch.bfloat16) * 0.25
        pos = torch.arange(8186, 8186 + t, dtype=torch.int64)

        q_m, k_m, v_m, rel_m, tau_m = inkling2_attention_prologue(
            q, k, v, r, q_scale, r_scale, rel_proj, pos, is_full_layer=True, materialize_rel_logits=True
        )
        q_o, k_o, v_o, r_eff, tau_o = inkling2_attention_prologue(
            q, k, v, r, q_scale, r_scale, rel_proj, pos, is_full_layer=True, materialize_rel_logits=False
        )
        assert _diff_bits_bf16(q_m, q_o) == 0
        assert _diff_bits_bf16(k_m, k_o) == 0
        assert _diff_bits_bf16(v_m, v_o) == 0
        assert tau_m is not None and tau_o is not None and _diff_bits_f32(tau_m, tau_o) == 0
        assert r_eff.shape == (t, hq, D_REL)
        r_eff_direct = inkling2_r_l2_clip(r, r_scale, tau=tau_o)
        assert _diff_bits_bf16(r_eff, r_eff_direct) == 0

        rel_otf = inkling2_dot16_otf_reference(r_eff, rel_proj)
        assert _cosine_sim(rel_otf, rel_m) > 0.9999

        sinks = torch.randn(t, hq, dtype=torch.bfloat16) * 0.5
        gate = torch.randn(t, hq, d, dtype=torch.bfloat16) * 0.5
        cu = torch.tensor([0, 4, t], dtype=torch.int32)
        out_mat, lse_mat = inkling2_attention_forward_varlen(
            q_o, k_o, v_o, rel_otf, sinks, gate, cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True
        )
        out_otf, lse_otf = inkling2_attention_forward_varlen(
            q_o, k_o, v_o, None, sinks, gate, r_eff=r_eff, rel_proj=rel_proj, cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True
        )
        assert _diff_bits_bf16(out_mat, out_otf) == 0
        assert _diff_bits_f32(lse_mat, lse_otf) == 0

        kc, vc, bt, sk = _build_paged_kv(k_o, v_o, cu, page_size=4, shuffle=True, seed=3)
        out_p_otf, lse_p_otf = inkling2_attention_forward_paged(
            q_o, kc, vc, None, sinks, bt, sk, gate, r_eff=r_eff, rel_proj=rel_proj, cu_seqlens_q=cu, return_lse=True
        )
        assert _diff_bits_bf16(out_mat, out_p_otf) == 0
        assert _diff_bits_f32(lse_mat, lse_p_otf) == 0

        # Float64 autograd gradcheck through on-the-fly (r_eff, rel_proj) path.
        tq_g = 5
        cu_g = torch.tensor([0, 2, tq_g], dtype=torch.int32)
        qg = (torch.randn(tq_g, 3, 4, dtype=torch.float64) * 0.5).requires_grad_(True)
        kg = (torch.randn(tq_g, 1, 4, dtype=torch.float64) * 0.5).requires_grad_(True)
        vg = (torch.randn(tq_g, 1, 4, dtype=torch.float64) * 0.5).requires_grad_(True)
        reg = (torch.randn(tq_g, 3, D_REL, dtype=torch.float64) * 0.3).requires_grad_(True)
        rpg = (torch.randn(D_REL, 8, dtype=torch.float64) * 0.3).requires_grad_(True)
        sg = (torch.randn(tq_g, 3, dtype=torch.float64) * 0.5).requires_grad_(True)
        gg = (torch.randn(tq_g, 3, 4, dtype=torch.float64) * 0.5).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda q_, k_, v_, re_, rp_, s_, g_: inkling2_attention(
                q_, k_, v_, None, s_, g_, r_eff=re_, rel_proj=rp_, cu_seqlens_q=cu_g, cu_seqlens_k=cu_g, region_size=64
            ),
            (qg, kg, vg, reg, rpg, sg, gg),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


# ============================================================================
# 3. Pure-CPU Attention Oracle, Gate 2 Fidelity & Float64 Gradcheck
# ============================================================================


class TestInkling2AttentionCPU:
    @pytest.mark.parametrize("is_local", [False, True])
    @pytest.mark.parametrize("has_gate", [True, False])
    def test_fixed_region_reference_matches_semantic_oracle_fp64_and_bf16(
        self, is_local: bool, has_gate: bool
    ) -> None:
        torch.manual_seed(17 + int(is_local) * 3 + int(has_gate))
        hq, hkv, d, e_rel = 6, 1, 16, 12
        cu_q = torch.tensor([0, 5, 19], dtype=torch.int32)
        cu_k = torch.tensor([0, 11, 25], dtype=torch.int32)  # prefix-causal: past=6 for both seqs
        tq, tk = int(cu_q[-1]), int(cu_k[-1])
        win = 10

        q = torch.randn(tq, hq, d, dtype=torch.float64) * 0.6
        k = torch.randn(tk, hkv, d, dtype=torch.float64) * 0.6
        v = torch.randn(tk, hkv, d, dtype=torch.float64) * 0.6
        rel = torch.randn(tq, hq, e_rel, dtype=torch.float64) * 0.5
        sinks = torch.randn(tq, hq, dtype=torch.float64) * 1.5
        gate = torch.randn(tq, hq, d, dtype=torch.float64) if has_gate else None

        # Float64: fixed-region merge matches untouched HF semantic oracle to ~1e-12!
        ref_f64 = inkling2_attention_reference(
            q,
            k,
            v,
            rel,
            sinks,
            gate,
            is_local=is_local,
            window_size=win,
            region_size=8,
            kv_tile=4,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
        )
        sem_f64 = inkling2_attention_semantic_oracle(
            q,
            k,
            v,
            rel,
            sinks,
            gate,
            is_local=is_local,
            window_size=win,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
        )
        assert torch.allclose(ref_f64, sem_f64, atol=1e-11, rtol=1e-11)

        # BF16 Gate 2 parity + negative controls
        qb, kb, vb = q.bfloat16(), k.bfloat16(), v.bfloat16()
        relb, sinksb = rel.bfloat16(), sinks.bfloat16()
        gateb = gate.bfloat16() if gate is not None else None
        ref_bf16 = inkling2_attention_reference(
            qb,
            kb,
            vb,
            relb,
            sinksb,
            gateb,
            is_local=is_local,
            window_size=win,
            region_size=8,
            kv_tile=4,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
        )
        sem_bf16 = inkling2_attention_semantic_oracle(
            qb,
            kb,
            vb,
            relb,
            sinksb,
            gateb,
            is_local=is_local,
            window_size=win,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
        )
        assert _cosine_sim(ref_bf16, sem_bf16) > 0.9999
        assert (ref_bf16.float() - sem_bf16.float()).abs().mean().item() < 2e-3

        # Negative control: shifting sinks by +5 must sharply break parity.
        neg_sink = inkling2_attention_reference(
            qb,
            kb,
            vb,
            relb,
            sinksb + 5.0,
            gateb,
            is_local=is_local,
            window_size=win,
            region_size=8,
            kv_tile=4,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
        )
        assert (neg_sink.float() - sem_bf16.float()).abs().mean().item() > 0.05

    def test_cpu_paged_reference_matches_contiguous_bitwise_and_empty_seq_safe(self) -> None:
        torch.manual_seed(123)
        hq, hkv, d, e_rel = 6, 1, 16, 16
        cu_q = torch.tensor([0, 3, 10, 10], dtype=torch.int32)
        cu_k = torch.tensor([0, 9, 21, 21], dtype=torch.int32)  # includes empty seq b=2!
        tq, tk = int(cu_q[-1]), int(cu_k[-1])

        q = torch.randn(tq, hq, d, dtype=torch.bfloat16) * 0.5
        k = torch.randn(tk, hkv, d, dtype=torch.bfloat16) * 0.5
        v = torch.randn(tk, hkv, d, dtype=torch.bfloat16) * 0.5
        rel = torch.randn(tq, hq, e_rel, dtype=torch.bfloat16) * 0.3
        sinks = torch.randn(tq, hq, dtype=torch.bfloat16)
        gate = torch.randn(tq, hq, d, dtype=torch.bfloat16)

        k_cache, v_cache, bt, sk = _build_paged_kv(k, v, cu_k, page_size=7, shuffle=True, seed=9)
        out_varlen, lse_varlen = inkling2_attention_forward_varlen(
            q,
            k,
            v,
            rel,
            sinks,
            gate,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            is_local=True,
            window_size=12,
            region_size=64,
            return_lse=True,
        )
        out_paged, lse_paged = inkling2_attention_forward_paged(
            q,
            k_cache,
            v_cache,
            rel,
            sinks,
            bt,
            sk,
            gate,
            cu_seqlens_q=cu_q,
            is_local=True,
            window_size=12,
            region_size=64,
            return_lse=True,
        )
        assert _diff_bits_bf16(out_varlen, out_paged) == 0
        assert _diff_bits_f32(lse_varlen, lse_paged) == 0

        # Zero-key sequence produces exact 0.0 output and -inf LSE (no NaNs).
        q0 = torch.randn(1, hq, d, dtype=torch.bfloat16)
        k0 = torch.empty((0, hkv, d), dtype=torch.bfloat16)
        v0 = torch.empty((0, hkv, d), dtype=torch.bfloat16)
        out0, lse0 = inkling2_attention_forward_varlen(
            q0,
            k0,
            v0,
            torch.zeros(1, hq, e_rel, dtype=torch.bfloat16),
            torch.zeros(1, hq, dtype=torch.bfloat16),
            torch.zeros(1, hq, d, dtype=torch.bfloat16),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 0], dtype=torch.int32),
            return_lse=True,
        )
        assert torch.equal(out0, torch.zeros_like(out0))
        assert torch.isneginf(lse0).all()

    @pytest.mark.parametrize("is_local", [False, True])
    @pytest.mark.parametrize("has_gate", [True, False])
    def test_attention_autograd_gradcheck_float64(self, is_local: bool, has_gate: bool) -> None:
        torch.manual_seed(77 + int(is_local) * 5 + int(has_gate))
        hq, hkv, d, e_rel = 6, 1, 6, 8
        cu_q = torch.tensor([0, 3, 7], dtype=torch.int32)
        cu_k = torch.tensor([0, 5, 11], dtype=torch.int32)  # past = 2 on both packed sequences
        tq, tk = int(cu_q[-1]), int(cu_k[-1])
        win = 5

        q = (torch.randn(tq, hq, d, dtype=torch.float64) * 0.5).requires_grad_(True)
        k = (torch.randn(tk, hkv, d, dtype=torch.float64) * 0.5).requires_grad_(True)
        v = (torch.randn(tk, hkv, d, dtype=torch.float64) * 0.5).requires_grad_(True)
        rel = (torch.randn(tq, hq, e_rel, dtype=torch.float64) * 0.4).requires_grad_(True)
        sinks = (torch.randn(tq, hq, dtype=torch.float64) * 0.8).requires_grad_(True)

        if has_gate:
            gate = (torch.randn(tq, hq, d, dtype=torch.float64) * 0.5).requires_grad_(True)
            assert torch.autograd.gradcheck(
                lambda q_, k_, v_, r_, s_, g_: inkling2_attention(
                    q_,
                    k_,
                    v_,
                    r_,
                    s_,
                    g_,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    is_local=is_local,
                    window_size=win,
                    region_size=64,
                ),
                (q, k, v, rel, sinks, gate),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
        else:
            assert torch.autograd.gradcheck(
                lambda q_, k_, v_, r_, s_: inkling2_attention(
                    q_,
                    k_,
                    v_,
                    r_,
                    s_,
                    None,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    is_local=is_local,
                    window_size=win,
                    region_size=64,
                ),
                (q, k, v, rel, sinks),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )


# ============================================================================
# 4. SM100 GPU Tests: 0-ULP P == D == F, +1 Lengths, Backward & CUDA Graph
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
class TestInkling2PrologueSM100:
    @pytest.mark.parametrize("is_full_layer", [False, True])
    @pytest.mark.parametrize("tp_heads", [(6, 1), (48, 8)])
    def test_prologue_0ulp_batch_invariance_and_backward(
        self, is_full_layer: bool, tp_heads: tuple[int, int]
    ) -> None:
        device = _require_sm100()
        hq, hkv = tp_heads
        torch.manual_seed(11 + int(is_full_layer) + hq)
        t_full = 1025
        q = (torch.randn(t_full, hq, D, device=device, dtype=torch.bfloat16) * 5.0).contiguous()
        k = (torch.randn(t_full, hkv, D, device=device, dtype=torch.bfloat16) * 5.0).contiguous()
        v = (torch.randn(t_full, hkv, D, device=device, dtype=torch.bfloat16) * 2.0).contiguous()
        r = (torch.randn(t_full, hq, D_REL, device=device, dtype=torch.bfloat16) * 4.0).contiguous()
        q_scale = (torch.randn(hq, D, device=device, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()
        r_scale = (torch.randn(hq, D_REL, device=device, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()
        rel_proj = (torch.randn(D_REL, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        pos = torch.arange(8000, 8000 + t_full, device=device, dtype=torch.int64)

        q_f, k_f, v_f, rel_f, tau_f = inkling2_attention_prologue(
            q, k, v, r, q_scale, r_scale, rel_proj, pos, is_full_layer=is_full_layer
        )
        # Single-token decode (T=1) & short verify (T=7) must be 0-ULP identical to T=1025.
        for sl in (slice(0, 1), slice(512, 513), slice(1018, 1025)):
            q_d, k_d, v_d, rel_d, tau_d = inkling2_attention_prologue(
                q[sl], k[sl], v[sl], r[sl], q_scale, r_scale, rel_proj, pos[sl], is_full_layer=is_full_layer
            )
            assert _diff_bits_bf16(q_f[sl], q_d) == 0
            assert _diff_bits_bf16(k_f[sl], k_d) == 0
            assert _diff_bits_bf16(v_f[sl], v_d) == 0
            assert _diff_bits_bf16(rel_f[sl], rel_d) == 0
            if is_full_layer:
                assert tau_f is not None and tau_d is not None
                assert _diff_bits_f32(tau_f[sl], tau_d) == 0

        # Backward parity against PyTorch FP32 autograd on a representative slice.
        t_b = 129
        qb = q[:t_b].detach().clone().requires_grad_(True)
        kb = k[:t_b].detach().clone().requires_grad_(True)
        vb = v[:t_b].detach().clone().requires_grad_(True)
        rb = r[:t_b].detach().clone().requires_grad_(True)
        qsb = q_scale.detach().clone().requires_grad_(True)
        rsb = r_scale.detach().clone().requires_grad_(True)
        rpb = rel_proj.detach().clone().requires_grad_(True)
        pb = pos[:t_b]

        qo, ko, vo, relo, _ = inkling2_attention_prologue(
            qb, kb, vb, rb, qsb, rsb, rpb, pb, is_full_layer=is_full_layer
        )
        gq = torch.randn_like(qo)
        gk = torch.randn_like(ko)
        gv = torch.randn_like(vo)
        gr = torch.randn_like(relo)
        (qo * gq).sum().add((ko * gk).sum()).add((vo * gv).sum()).add((relo * gr).sum()).backward()

        # Reference in FP32
        qr = q[:t_b].float().detach().requires_grad_(True)
        kr = k[:t_b].float().detach().requires_grad_(True)
        vr = v[:t_b].float().detach().requires_grad_(True)
        rr = r[:t_b].float().detach().requires_grad_(True)
        qsr = q_scale.float().detach().requires_grad_(True)
        rsr = r_scale.float().detach().requires_grad_(True)
        rpr = rel_proj.float().detach().requires_grad_(True)
        qor, kor, vor, relor, _ = inkling2_attention_prologue(
            qr, kr, vr, rr, qsr, rsr, rpr, pb, is_full_layer=is_full_layer
        )
        (
            (qor * gq.float()).sum()
            + (kor * gk.float()).sum()
            + (vor * gv.float()).sum()
            + (relor * gr.float()).sum()
        ).backward()

        for got, ref in (
            (qb.grad, qr.grad),
            (kb.grad, kr.grad),
            (vb.grad, vr.grad),
            (rb.grad, rr.grad),
            (qsb.grad, qsr.grad),
            (rsb.grad, rsr.grad),
            (rpb.grad, rpr.grad),
        ):
            assert got is not None and ref is not None
            assert _cosine_sim(got, ref) > 0.998


@pytest.mark.gpu
@pytest.mark.sm100
class TestInkling2AttentionSM100:
    @pytest.mark.parametrize("seq_len", [1, 7, 129, 513, 1025, 2049])
    @pytest.mark.parametrize("is_local", [False, True])
    @pytest.mark.parametrize("has_gate", [True, False])
    def test_gate1_0ulp_pdf_plus1_lengths(
        self, seq_len: int, is_local: bool, has_gate: bool
    ) -> None:
        """Gate 1: F (varlen) == P (paged virtual) == P_chunked == D_single == D_split (0-ULP)."""
        device = _require_sm100()
        hq, hkv = 6, 1  # TP=8 production head layout (GQA=6)
        torch.manual_seed(100 + seq_len + int(is_local) * 7 + int(has_gate))

        q = (torch.randn(seq_len, hq, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn(seq_len, hkv, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn(seq_len, hkv, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        rel = (torch.randn(seq_len, hq, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
        sinks = (torch.randn(seq_len, hq, device=device, dtype=torch.bfloat16) * 0.8).contiguous()
        gate = (
            (torch.randn(seq_len, hq, D, device=device, dtype=torch.bfloat16) * 0.7).contiguous()
            if has_gate
            else None
        )
        # Stress lazy rescaling on multi-region lengths
        if seq_len >= 513:
            q[:, 0, 0] = 2.0
            k[:, 0, 0] = ((seq_len - torch.arange(seq_len, device=device)) * 0.05).bfloat16()

        cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

        # 1. Training Forward (F) — contiguous varlen
        out_f, lse_f = inkling2_attention_forward_varlen(
            q,
            k,
            v,
            rel,
            sinks,
            gate,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=seq_len,
            is_local=is_local,
            return_lse=True,
        )

        # 2. Paged Virtual-Split Prefill (P) with shuffled blocks (page_size=16)
        k_cache, v_cache, bt, sk = _build_paged_kv(k, v, cu, page_size=16, shuffle=True, seed=seq_len)
        out_p, lse_p = inkling2_attention_forward_paged(
            q,
            k_cache,
            v_cache,
            rel,
            sinks,
            bt,
            sk,
            gate,
            cu_seqlens_q=cu,
            max_seqlen_q=seq_len,
            is_local=is_local,
            return_lse=True,
            force_route="virtual",
        )
        assert _diff_bits_bf16(out_f, out_p) == 0
        assert _diff_bits_f32(lse_f, lse_p) == 0

        # 3. Single-token Paged Decode (D_single & D_split) on last token & a mid-sequence token
        probe_positions = sorted({0, seq_len // 2, seq_len - 1})
        for pos in probe_positions:
            q_step = q[pos : pos + 1]
            rel_step = rel[pos : pos + 1]
            sink_step = sinks[pos : pos + 1]
            gate_step = gate[pos : pos + 1] if gate is not None else None
            sk_step = torch.tensor([pos + 1], dtype=torch.int32, device=device)
            cu_step = torch.tensor([0, 1], dtype=torch.int32, device=device)

            out_ds, lse_ds = inkling2_attention_decode_paged(
                q_step,
                k_cache,
                v_cache,
                rel_step,
                sink_step,
                bt,
                sk_step,
                gate_step,
                cu_seqlens_q=cu_step,
                max_seqlen_q=1,
                is_local=is_local,
                return_lse=True,
                force_split=False,
            )
            out_sp, lse_sp = inkling2_attention_decode_paged(
                q_step,
                k_cache,
                v_cache,
                rel_step,
                sink_step,
                bt,
                sk_step,
                gate_step,
                cu_seqlens_q=cu_step,
                max_seqlen_q=1,
                is_local=is_local,
                return_lse=True,
                force_split=True,
            )
            assert _diff_bits_bf16(out_f[pos : pos + 1], out_ds) == 0
            assert _diff_bits_f32(lse_f[pos : pos + 1], lse_ds) == 0
            assert _diff_bits_bf16(out_f[pos : pos + 1], out_sp) == 0
            assert _diff_bits_f32(lse_f[pos : pos + 1], lse_sp) == 0

        # 4. Chunked Paged Prefill (2 unequal chunks) when seq_len >= 7
        if seq_len >= 7:
            split = seq_len // 3 + 1
            for start, end in ((0, split), (split, seq_len)):
                cu_c = torch.tensor([0, end - start], dtype=torch.int32, device=device)
                sk_c = torch.tensor([end], dtype=torch.int32, device=device)
                out_c, lse_c = inkling2_attention_forward_paged(
                    q[start:end],
                    k_cache,
                    v_cache,
                    rel[start:end],
                    sinks[start:end],
                    bt,
                    sk_c,
                    gate[start:end] if gate is not None else None,
                    cu_seqlens_q=cu_c,
                    max_seqlen_q=end - start,
                    is_local=is_local,
                    return_lse=True,
                )
                assert _diff_bits_bf16(out_f[start:end], out_c) == 0
                assert _diff_bits_f32(lse_f[start:end], lse_c) == 0

    @pytest.mark.parametrize("is_local", [False, True])
    def test_gate2_fidelity_and_packed_varlen_backward_sm100(self, is_local: bool) -> None:
        device = _require_sm100()
        hq, hkv = 12, 2  # GQA=6, 2 KV heads
        torch.manual_seed(2026 + int(is_local))
        lengths = [1, 7, 129, 513]
        cu = torch.tensor([0, 1, 8, 137, 650], dtype=torch.int32, device=device)
        total_t = int(cu[-1])

        q = (torch.randn(total_t, hq, D, device=device, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        k = (torch.randn(total_t, hkv, D, device=device, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        v = (torch.randn(total_t, hkv, D, device=device, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        rel = (torch.randn(total_t, hq, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        sinks = (torch.randn(total_t, hq, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        gate = (torch.randn(total_t, hq, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)

        out = inkling2_attention(
            q,
            k,
            v,
            rel,
            sinks,
            gate,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max(lengths),
            max_seqlen_k=max(lengths),
            is_local=is_local,
        )
        d_out = torch.randn_like(out)
        out.backward(d_out)

        # Untouched HF semantic oracle in FP32 on GPU for Gate 2 + backward reference
        qr = q.detach().float().requires_grad_(True)
        kr = k.detach().float().requires_grad_(True)
        vr = v.detach().float().requires_grad_(True)
        relr = rel.detach().float().requires_grad_(True)
        sinksr = sinks.detach().float().requires_grad_(True)
        gater = gate.detach().float().requires_grad_(True)
        out_sem = inkling2_attention_semantic_oracle(
            qr, kr, vr, relr, sinksr, gater, is_local=is_local, cu_seqlens_q=cu, cu_seqlens_k=cu
        )
        out_sem.backward(d_out.float())

        # Gate 2 forward fidelity
        assert _cosine_sim(out, out_sem) > 0.9995
        assert (out.float() - out_sem.float()).abs().mean().item() < 5e-3

        # Backward gradient fidelity across all 6 tensors
        for name, got, ref in (
            ("dQ", q.grad, qr.grad),
            ("dK", k.grad, kr.grad),
            ("dV", v.grad, vr.grad),
            ("d_rel_logits", rel.grad, relr.grad),
            ("d_sinks", sinks.grad, sinksr.grad),
            ("d_gate", gate.grad, gater.grad),
        ):
            assert got is not None and ref is not None, f"Missing grad for {name}"
            assert not got.isnan().any().item(), f"NaN in {name}"
            assert _cosine_sim(got, ref) > 0.995, f"Low cosine for {name}: {_cosine_sim(got, ref)}"

    @pytest.mark.parametrize("is_local", [False, True])
    @pytest.mark.parametrize("force_split", [True, False])
    def test_cuda_graph_changed_input_and_dynamic_seqused_k_replay(
        self, is_local: bool, force_split: bool
    ) -> None:
        device = _require_sm100()
        hq, hkv = 6, 1
        batch = 4
        max_kv = 1537
        torch.manual_seed(999 + int(is_local) * 3 + int(force_split))

        cu_k_init = torch.tensor([0, 1537, 2562, 3075, 3588], dtype=torch.int32, device=device)
        tk = int(cu_k_init[-1])
        k_all = torch.randn(tk, hkv, D, device=device, dtype=torch.bfloat16) * 0.5
        v_all = torch.randn(tk, hkv, D, device=device, dtype=torch.bfloat16) * 0.5
        k_cache, v_cache, bt, sk = _build_paged_kv(k_all, v_all, cu_k_init, page_size=64, shuffle=True, seed=5)

        q = torch.randn(batch, hq, D, device=device, dtype=torch.bfloat16) * 0.5
        rel = torch.randn(batch, hq, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.2
        sinks = torch.randn(batch, hq, device=device, dtype=torch.bfloat16) * 0.5
        gate = torch.randn(batch, hq, D, device=device, dtype=torch.bfloat16) * 0.5
        cu_q = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
        out_g = torch.empty_like(q)
        lse_g = torch.empty((batch, hq), dtype=torch.float32, device=device)
        ws = allocate_inkling2_decode_workspace(
            batch, hq, max_kv, device=device, is_local=is_local, max_seqlen_q=1
        )

        # Warmup outside capture
        inkling2_attention_decode_paged(
            q,
            k_cache,
            v_cache,
            rel,
            sinks,
            bt,
            sk,
            gate,
            cu_seqlens_q=cu_q,
            max_seqlen_q=1,
            is_local=is_local,
            out=out_g,
            lse=lse_g,
            return_lse=True,
            max_kv_len=max_kv,
            workspace=ws,
            force_split=force_split,
        )
        torch.cuda.synchronize(device)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                inkling2_attention_decode_paged(
                    q,
                    k_cache,
                    v_cache,
                    rel,
                    sinks,
                    bt,
                    sk,
                    gate,
                    cu_seqlens_q=cu_q,
                    max_seqlen_q=1,
                    is_local=is_local,
                    out=out_g,
                    lse=lse_g,
                    return_lse=True,
                    max_kv_len=max_kv,
                    workspace=ws,
                    force_split=force_split,
                )
        torch.cuda.synchronize(device)

        # Mutate inputs AND dynamically shrink seqused_k (tests zero stale partial workspace!)
        q.normal_(0.0, 0.5)
        rel.normal_(0.0, 0.2)
        sinks.normal_(0.0, 0.5)
        gate.normal_(0.0, 0.5)
        sk.copy_(torch.tensor([129, 7, 513, 1], dtype=torch.int32, device=device))

        with torch.cuda.stream(stream):
            graph.replay()
        torch.cuda.synchronize(device)

        out_eager, lse_eager = inkling2_attention_forward_paged(
            q,
            k_cache,
            v_cache,
            rel,
            sinks,
            bt,
            sk,
            gate,
            cu_seqlens_q=cu_q,
            max_seqlen_q=1,
            is_local=is_local,
            return_lse=True,
            force_route="virtual",
        )
        torch.cuda.synchronize(device)
        assert _diff_bits_bf16(out_g, out_eager) == 0
        assert _diff_bits_f32(lse_g, lse_eager) == 0

    @pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
    def test_write_kv_cache_paged_sm100_and_cuda_graph(self, slot_dtype: torch.dtype) -> None:
        device = _require_sm100()
        torch.manual_seed(1013)
        num_tokens, hkv, head_dim, num_blocks, page_size = 19, 8, D, 8, 16
        fused = torch.randn(num_tokens, hkv * head_dim * 3, device=device, dtype=torch.bfloat16)
        k = fused[:, : hkv * head_dim].view(num_tokens, hkv, head_dim)
        v = fused[:, hkv * head_dim : 2 * hkv * head_dim].view(num_tokens, hkv, head_dim)

        perm = torch.randperm(num_blocks * page_size, generator=torch.Generator().manual_seed(1013)).tolist()
        slots_list = [perm[i] if (i % 5 != 0) else -1 for i in range(num_tokens)]
        slot_mapping = torch.tensor(slots_list + [-1, -1], dtype=slot_dtype, device=device)

        kv_gpu = torch.full((num_blocks, 2, page_size, hkv, head_dim), -3.25, device=device, dtype=torch.bfloat16)
        kc_gpu, vc_gpu = kv_gpu.unbind(1)
        write_kv_cache_paged_inkling2(k, v, kc_gpu, vc_gpu, slot_mapping)

        kv_cpu = torch.full((num_blocks, 2, page_size, hkv, head_dim), -3.25, dtype=torch.bfloat16)
        kc_cpu, vc_cpu = kv_cpu.unbind(1)
        write_kv_cache_paged_inkling2(k.cpu(), v.cpu(), kc_cpu, vc_cpu, slot_mapping.cpu())
        assert _diff_bits_bf16(kc_gpu.cpu(), kc_cpu) == 0
        assert _diff_bits_bf16(vc_gpu.cpu(), vc_cpu) == 0

        # CUDA Graph capture + changed-input replay
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            write_kv_cache_paged_inkling2(k, v, kc_gpu, vc_gpu, slot_mapping)
        fused.normal_(0.0, 0.5)
        kv_gpu.fill_(-1.5)
        g.replay()
        kv_cpu2 = torch.full((num_blocks, 2, page_size, hkv, head_dim), -1.5, dtype=torch.bfloat16)
        kc_cpu2, vc_cpu2 = kv_cpu2.unbind(1)
        write_kv_cache_paged_inkling2(k.cpu(), v.cpu(), kc_cpu2, vc_cpu2, slot_mapping.cpu())
        assert _diff_bits_bf16(kc_gpu.cpu(), kc_cpu2) == 0
        assert _diff_bits_bf16(vc_gpu.cpu(), vc_cpu2) == 0

    @pytest.mark.parametrize("page_size", [16, 32, 64, 128, 256])
    @pytest.mark.parametrize("is_local", [False, True])
    def test_gate1_0ulp_cute_sm100_otf_rel_and_page_sizes(
        self, page_size: int, is_local: bool
    ) -> None:
        """Gate 1 + Gate 2 for SM100 CuTe on-the-fly ``r_eff @ rel_proj`` across all page sizes."""
        device = _require_sm100()
        hq, hkv = 6, 1
        seq_len = 513
        torch.manual_seed(404 + page_size + int(is_local) * 19)

        q = (torch.randn(seq_len, hq, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn(seq_len, hkv, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn(seq_len, hkv, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        r_eff = (torch.randn(seq_len, hq, D_REL, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        rel_proj = (torch.randn(D_REL, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.15).contiguous()
        sinks = (torch.randn(seq_len, hq, device=device, dtype=torch.bfloat16) * 0.6).contiguous()
        gate = (torch.randn(seq_len, hq, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

        out_f, lse_f = inkling2_attention_forward_varlen(
            q,
            k,
            v,
            None,
            sinks,
            gate,
            r_eff=r_eff,
            rel_proj=rel_proj,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=seq_len,
            is_local=is_local,
            return_lse=True,
        )

        k_cache, v_cache, bt, sk = _build_paged_kv(k, v, cu, page_size=page_size, shuffle=True, seed=page_size)
        out_p, lse_p = inkling2_attention_forward_paged(
            q,
            k_cache,
            v_cache,
            None,
            sinks,
            bt,
            sk,
            gate,
            r_eff=r_eff,
            rel_proj=rel_proj,
            cu_seqlens_q=cu,
            max_seqlen_q=seq_len,
            is_local=is_local,
            return_lse=True,
            force_route="virtual",
        )
        assert _diff_bits_bf16(out_f, out_p) == 0
        assert _diff_bits_f32(lse_f, lse_p) == 0

        for pos in (0, 256, seq_len - 1):
            sk_step = torch.tensor([pos + 1], dtype=torch.int32, device=device)
            cu_step = torch.tensor([0, 1], dtype=torch.int32, device=device)
            for force_split in (False, True):
                out_d, lse_d = inkling2_attention_decode_paged(
                    q[pos : pos + 1],
                    k_cache,
                    v_cache,
                    None,
                    sinks[pos : pos + 1],
                    bt,
                    sk_step,
                    gate[pos : pos + 1],
                    r_eff=r_eff[pos : pos + 1],
                    rel_proj=rel_proj,
                    cu_seqlens_q=cu_step,
                    max_seqlen_q=1,
                    is_local=is_local,
                    return_lse=True,
                    force_split=force_split,
                )
                assert _diff_bits_bf16(out_f[pos : pos + 1], out_d) == 0
                assert _diff_bits_f32(lse_f[pos : pos + 1], lse_d) == 0

        # Gate 2 fidelity vs HF semantic oracle
        rel_ref = inkling2_dot16_otf_reference(r_eff, rel_proj)
        out_sem = inkling2_attention_semantic_oracle(
            q.float(), k.float(), v.float(), rel_ref.float(), sinks.float(), gate.float(),
            is_local=is_local, cu_seqlens_q=cu, cu_seqlens_k=cu,
        )
        assert _cosine_sim(out_f, out_sem) > 0.9995
        assert (out_f.float() - out_sem.float()).abs().mean().item() < 5e-3

    @pytest.mark.parametrize("is_local", [False, True])
    def test_gate1_0ulp_page_size_256_pdf_materialized_rel(self, is_local: bool) -> None:
        """Gate 1: native SM100 CuTe page_size=256 P == D == F (0-ULP) across 6 shuffled pages."""
        from invariant_kernel.kernels.inkling2.attention_cute_sm100 import (
            can_use_inkling2_cute_paged,
        )

        device = _require_sm100()
        hq, hkv = 6, 1  # TP=8 production head layout (GQA=6)
        seq_len = 1281  # Spans 6 256-token pages (0..5), exceeds W_SWA=1024, +1 partial tail
        torch.manual_seed(2560 + int(is_local) * 31)

        q = (torch.randn(seq_len, hq, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn(seq_len, hkv, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn(seq_len, hkv, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        rel = (torch.randn(seq_len, hq, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
        sinks = (torch.randn(seq_len, hq, device=device, dtype=torch.bfloat16) * 0.7).contiguous()
        gate = (torch.randn(seq_len, hq, D, device=device, dtype=torch.bfloat16) * 0.6).contiguous()
        cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

        region_size = R_SWA if is_local else R_GLOBAL
        out_f, lse_f = inkling2_attention_forward_varlen(
            q,
            k,
            v,
            rel,
            sinks,
            gate,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=seq_len,
            is_local=is_local,
            region_size=region_size,
            return_lse=True,
        )

        k_cache, v_cache, bt, sk = _build_paged_kv(k, v, cu, page_size=256, shuffle=True, seed=256)
        assert can_use_inkling2_cute_paged(
            q,
            k_cache,
            v_cache,
            rel,
            sinks,
            gate,
            region_size=region_size,
            window_size=W_SWA,
            is_local=is_local,
        )

        # 1. Paged Prefill (P) at page_size=256
        out_p, lse_p = inkling2_attention_forward_paged(
            q,
            k_cache,
            v_cache,
            rel,
            sinks,
            bt,
            sk,
            gate,
            cu_seqlens_q=cu,
            max_seqlen_q=seq_len,
            is_local=is_local,
            region_size=region_size,
            return_lse=True,
            force_route="virtual",
        )
        assert _diff_bits_bf16(out_f, out_p) == 0
        assert _diff_bits_f32(lse_f, lse_p) == 0

        # 2. Chunked Paged Prefill crossing 256-token page boundary
        split = 319
        for start, end in ((0, split), (split, seq_len)):
            cu_c = torch.tensor([0, end - start], dtype=torch.int32, device=device)
            sk_c = torch.tensor([end], dtype=torch.int32, device=device)
            out_c, lse_c = inkling2_attention_forward_paged(
                q[start:end],
                k_cache,
                v_cache,
                rel[start:end],
                sinks[start:end],
                bt,
                sk_c,
                gate[start:end],
                cu_seqlens_q=cu_c,
                max_seqlen_q=end - start,
                is_local=is_local,
                region_size=region_size,
                return_lse=True,
            )
            assert _diff_bits_bf16(out_f[start:end], out_c) == 0
            assert _diff_bits_f32(lse_f[start:end], lse_c) == 0

        # 3. Paged Decode (D_single & D_split) probing all 4 sub-tiles (t_sub in 0..3) & page edges
        for pos in (0, 65, 193, 255, 256, 513, 1025, seq_len - 1):
            cu_step = torch.tensor([0, 1], dtype=torch.int32, device=device)
            sk_step = torch.tensor([pos + 1], dtype=torch.int32, device=device)
            for force_split in (False, True):
                out_d, lse_d = inkling2_attention_decode_paged(
                    q[pos : pos + 1],
                    k_cache,
                    v_cache,
                    rel[pos : pos + 1],
                    sinks[pos : pos + 1],
                    bt,
                    sk_step,
                    gate[pos : pos + 1],
                    cu_seqlens_q=cu_step,
                    max_seqlen_q=1,
                    is_local=is_local,
                    region_size=region_size,
                    return_lse=True,
                    force_split=force_split,
                )
                assert _diff_bits_bf16(out_f[pos : pos + 1], out_d) == 0
                assert _diff_bits_f32(lse_f[pos : pos + 1], lse_d) == 0

    @pytest.mark.parametrize("is_local", [False, True])
    @pytest.mark.parametrize("has_gate", [True, False])
    def test_cute_sm100_bwd_route_and_parity_vs_triton_and_oracle(
        self, is_local: bool, has_gate: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify SM100 Wave-2 OTF CuTe backward routes natively and matches Triton + FP32 oracle across +1 & empty docs."""
        from invariant_kernel.kernels.inkling2 import attention as attn_mod
        from invariant_kernel.kernels.inkling2.attention import (
            inkling2_attention_backward_otf,
            inkling2_dot16_otf_reference,
        )
        from invariant_kernel.kernels.inkling2.attention_bwd_cute_sm100 import (
            can_use_inkling2_cute_bwd_otf,
        )

        device = _require_sm100()
        hq, hkv = 12, 2  # GQA=6, 2 KV heads
        torch.manual_seed(3031 + int(is_local) * 11 + int(has_gate) * 3)
        # Packed multi-doc with empty doc, +1 partial tiles (<64, <128, >128), and >W_SWA=1024.
        lengths = [0, 1, 7, 129, 1025]
        cu_list = [0]
        for ln in lengths:
            cu_list.append(cu_list[-1] + ln)
        cu = torch.tensor(cu_list, dtype=torch.int32, device=device)
        total_t = cu_list[-1]
        max_len = max(lengths)

        q = (torch.randn(total_t, hq, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        k = (torch.randn(total_t, hkv, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        v = (torch.randn(total_t, hkv, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()
        r_eff = (torch.randn(total_t, hq, D_REL, device=device, dtype=torch.bfloat16) * 0.3).contiguous()
        rel_proj = (torch.randn(D_REL, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
        sinks = (torch.randn(total_t, hq, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        gate = (
            (torch.randn(total_t, hq, D, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
            if has_gate
            else None
        )
        d_out = (torch.randn(total_t, hq, D, device=device, dtype=torch.bfloat16) * 0.4).contiguous()

        out, lse_nat, o_sink = inkling2_attention_forward_varlen(
            q,
            k,
            v,
            None,
            sinks,
            gate,
            r_eff=r_eff,
            rel_proj=rel_proj,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max_len,
            is_local=is_local,
            return_lse=True,
            return_o_sink=True,
        )

        # Spy to confirm SM100 Wave-2 OTF CuTe backward kernel actually executed (zero silent Triton fallback)
        called = {"otf": 0}
        orig_otf = attn_mod._launch_cute_bwd_otf

        def _spy_otf(*args, **kwargs):
            called["otf"] += 1
            return orig_otf(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(attn_mod, "_launch_cute_bwd_otf", _spy_otf)
            cute_grads = inkling2_attention_backward_otf(
                d_out,
                q,
                k,
                v,
                r_eff,
                rel_proj,
                sinks,
                o_sink,
                lse_nat,
                gate=gate,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max_len,
                max_seqlen_k=max_len,
                is_local=is_local,
            )
        assert called == {"otf": 1}, f"Expected Wave-2 OTF CuTe bwd dispatch, got {called}"

        # Compare against materialized Triton fallback on identical inputs
        with monkeypatch.context() as mp:
            mp.setattr(attn_mod, "_can_use_cute_bwd_otf", lambda *a, **kw: False)
            triton_grads = inkling2_attention_backward_otf(
                d_out,
                q,
                k,
                v,
                r_eff,
                rel_proj,
                sinks,
                o_sink,
                lse_nat,
                gate=gate,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max_len,
                max_seqlen_k=max_len,
                is_local=is_local,
            )

        # Compare against FP32 semantic oracle autograd
        qr = q.float().requires_grad_(True)
        kr = k.float().requires_grad_(True)
        vr = v.float().requires_grad_(True)
        rr = r_eff.float().requires_grad_(True)
        rpr = rel_proj.float().requires_grad_(True)
        relr = torch.matmul(rr, rpr)
        sinksr = sinks.float().requires_grad_(True)
        gater = gate.float().requires_grad_(True) if gate is not None else None
        out_sem = inkling2_attention_semantic_oracle(
            qr, kr, vr, relr, sinksr, gater, is_local=is_local, cu_seqlens_q=cu, cu_seqlens_k=cu
        )
        out_sem.backward(d_out.float())
        oracle_grads = (
            qr.grad,
            kr.grad,
            vr.grad,
            rr.grad,
            rpr.grad,
            sinksr.grad,
            gater.grad if gater is not None else None,
        )

        names = ("dQ", "dK", "dV", "d_r_eff", "d_rel_proj", "d_sinks", "d_gate")
        for name, g_cute, g_tri, g_ref in zip(names, cute_grads, triton_grads, oracle_grads):
            if not has_gate and name == "d_gate":
                assert g_cute is None and g_tri is None
                continue
            assert g_cute is not None and g_tri is not None and g_ref is not None
            assert torch.isfinite(g_cute).all().item(), f"Non-finite value in CuTe {name}"
            cos_tri = _cosine_sim(g_cute, g_tri)
            cos_ref = _cosine_sim(g_cute, g_ref)
            mae_tri = (g_cute.float() - g_tri.float()).abs().mean().item()
            assert cos_tri > 0.9995, f"CuTe vs Triton low cosine for {name}: {cos_tri}"
            assert mae_tri < 2e-3, f"CuTe vs Triton high MAE for {name}: {mae_tri}"
            assert cos_ref > 0.997, f"CuTe vs Oracle low cosine for {name}: {cos_ref}"
        assert callable(can_use_inkling2_cute_bwd_otf)
        assert callable(inkling2_dot16_otf_reference)

    def test_tiled_prologue_l2_clip_and_v_rms_norm_0ulp_batch_invariance(self) -> None:
        """Verify tiled L2 clip (Q/K D=128, R D=16) and weightless V RMSNorm are 0-ULP batch-invariant."""
        device = _require_sm100()
        torch.manual_seed(5051)
        t_full, hq, hkv = 1025, 12, 2
        q = torch.randn(t_full, hq, D, device=device, dtype=torch.bfloat16) * 2.5
        k = torch.randn(t_full, hkv, D, device=device, dtype=torch.bfloat16) * 2.5
        v = torch.randn(t_full, hkv, D, device=device, dtype=torch.bfloat16) * 1.5
        r = torch.randn(t_full, hq, D_REL, device=device, dtype=torch.bfloat16) * 2.5
        q_scale = torch.randn(hq, D, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
        r_scale = torch.randn(hq, D_REL, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
        pos = torch.arange(t_full, device=device, dtype=torch.int32)
        tau = compute_log_scaling_tau(pos)

        q_ref = inkling2_q_l2_clip(q, q_scale, tau=tau)
        k_ref = inkling2_k_l2_clip(k)
        v_ref = inkling2_v_rms_norm(v)
        r_ref = inkling2_r_l2_clip(r, r_scale, tau=tau)

        # Every prefix/decode batch size across tile boundaries (16 & 32 rows/CTA) must be 0-ULP identical
        for n in (1, 7, 16, 17, 32, 33, 129, 513):
            assert _diff_bits_bf16(inkling2_q_l2_clip(q[:n], q_scale, tau=tau[:n]), q_ref[:n]) == 0
            assert _diff_bits_bf16(inkling2_k_l2_clip(k[:n]), k_ref[:n]) == 0
            assert _diff_bits_bf16(inkling2_v_rms_norm(v[:n]), v_ref[:n]) == 0
            assert _diff_bits_bf16(inkling2_r_l2_clip(r[:n], r_scale, tau=tau[:n]), r_ref[:n]) == 0


def test_r2_p1_23_inkling2_prefill_grid_dim_x_overflow_guard_and_batch_slicing_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P1-23: omitted max_seqlen_q tightens singleton docs and wide host slicing caps gridDim.x <= INT32_MAX."""
    from invariant_kernel.kernels.common import degradation as deg_mod
    from invariant_kernel.kernels.inkling2 import (
        attention as ink_attn,
        attention_cute_sm100 as ink_cute,
    )

    batch = 262_144
    cu_q = torch.arange(0, batch + 1, dtype=torch.int32)
    deg_mod.reset_degradations()
    try:
        # 262,144 singleton docs with omitted max_seqlen_q: worst product 262144*2048*6 = 3.22B > INT32_MAX.
        tight_mq = ink_attn._resolve_inkling2_launch_max_seqlen_q(
            cu_q,
            batch,
            max_seqlen_q_provided=False,
            batch=batch,
            gqa=6,
            cta_bm=128,
            op_name="inkling2_attention_forward",
        )
        assert tight_mq == 1
        snap = deg_mod.snapshot_degradations()
        assert any(r["full_code"] == "inkling2_attn/inkling2_max_seqlen_q_missing_sync" for r in snap)
    finally:
        deg_mod.reset_degradations()

    # Even when max_seqlen_q is explicitly huge (262,144 -> num_m_blocks=2048, product 3.22B > INT32_MAX),
    # launch_inkling2_cute_prefill_varlen slices along batch with exact cu_seqlens sub-windows.
    launches: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        ink_cute,
        "_get_dummies",
        lambda _d: {"rel_proj_t": None, "lse": None, "bt": None},
    )

    def _fake_fn(
        _q, _k, _v, _rel, _rp, _sinks, _gate, _out, _lse, _osink,
        cu_q_sub, cu_k_sub, _bt, _inv_s, _s_log2, b_sub, _hq, num_m_blocks,
    ):
        grid_x = int(b_sub) * int(num_m_blocks) * 6
        assert 0 < grid_x <= ink_cute._CUDA_MAX_GRID_X
        assert int(cu_q_sub.shape[0]) == int(b_sub) + 1
        assert int(cu_k_sub.shape[0]) == int(b_sub) + 1
        launches.append(
            (int(cu_q_sub[0].item()), int(cu_q_sub[-1].item()), int(b_sub), grid_x)
        )

    monkeypatch.setattr(ink_cute, "_compile_prefill_kernel", lambda **_kw: _fake_fn)
    dummy_q = torch.empty((1, 6, 128), dtype=torch.bfloat16)
    dummy_k = torch.empty((1, 1, 128), dtype=torch.bfloat16)
    dummy_rel = torch.empty((1, 6, 136), dtype=torch.bfloat16)
    dummy_sinks = torch.empty((1, 6), dtype=torch.bfloat16)
    ink_cute.launch_inkling2_cute_prefill_varlen(
        dummy_q,
        dummy_k,
        dummy_k,
        dummy_rel,
        dummy_sinks,
        None,
        dummy_q,
        None,
        None,
        cu_q,
        cu_q,
        max_seqlen_q=262_144,
        is_local=True,
        region_size=128,
        softmax_scale=128.0 ** -0.5,
    )
    assert len(launches) == 2
    assert launches[0][0] == 0 and launches[-1][1] == batch
    assert launches[0][1] == launches[1][0]
    assert sum(b_sub for _, _, b_sub, _ in launches) == batch
