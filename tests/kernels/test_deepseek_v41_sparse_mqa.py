# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for DeepSeek-V4.1-Flash 0-ULP SM100 CSA2 Sparse MQA, Spec, and Grouped ``wo_a``.

Covers:
- Pure-CPU frozen ``DeepseekV41ModelSpec`` contract against official ``config.json``
  constants, layer routing helpers, and fail-closed validation.
- Pure-CPU static AST hygiene: acyclic boundaries (zero cross-model or private
  common imports), Decision 0011 (zero non-I/O env switches), zero literal SM counts,
  ``torch.cuda.set_device`` + ``.reshape`` in every autograd ``backward``, and
  AOT precompile coverage.
- CPU & CUDA left-aligned fixed-width ``W=128`` sliding-window index builder
  (:func:`dsv41_build_window_topk_idxs`) avoiding prefill/decode ``BK=64`` shifts.
- Paged & ring-buffer KV cache writers (:func:`dsv41_mqa_write_kv_cache`,
  :func:`dsv41_mqa_write_window_ring_cache`) with shuffled slots, negative-slot
  skips, poisoned blocks, and CUDA Graph capture/replay.
- Gate 1 (``0-ULP``, ``diff_bits == 0`` on both ``out`` and base-2 ``lse``):
  - ``P == D == F`` across contiguous, 4D batched, packed multi-doc varlen,
    shuffled paged (``block_size in {7, 13, 16, 64}``), chunked paged prefill,
    and zero-copy dual-pool window + compressed paged decode;
  - ``TP=1 (H=64) == TP=8 (H_local=8)`` across all 8 TP ranks plus arbitrary ``H``;
  - ``B=1 == B=N`` and Split-KV == Virtual-Split;
  - ``+1`` arbitrary lengths (``K_sel in {17, 64, 65, 128, 129, 513, 640, 641}``)
    enforced strictly on native SM100 CuTe ``tcgen05`` (Triton fallback forbidden);
  - All-``-1`` rows (exact ``0.0`` output, finite base-2 ``lse``, zero NaN) and
    overflow-safe ``attn_sink > scores_max`` (``+25.0``);
  - Changed-input CUDA Graph capture & replay (paged decode, dual-paged decode,
    grouped ``wo_a`` BF16 & FP8).
- Gate 1 & Gate 2 for Grouped ``wo_a`` (``o_groups=8, o_lora_rank=1024, K=4096``):
  - BF16 Lean / QuACK Head-First CLC and ``1x128/128x128`` UE8M0 FP8 W8A8
    ``0-ULP`` across ``TP=1 (G=8) == TP=8 (G=1)`` and ``T=1..2049``, 2D vs 3D
    weights, row-major ``w_scale`` auto-normalization, and fail-closed
    ``use_ue8m0=False``.
- Gate 2 independent pure-PyTorch FP64 forward oracle + negative controls and
  FP64 autograd gradcheck for ``dQ``, ``dKV``, ``d_attn_sink`` (SM100 CuTe Pure-FP8
  and Triton BF16 fallback), and grouped ``wo_a`` BF16/FP8 (STE + ``fp8_backward=True``),
  including strided non-contiguous gradients with poisoned odd columns.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128
from invariant_kernel.kernels.deepseek_v41 import (
    ALL_DEEPSEEK_V41_SPECS,
    DEEPSEEK_V41_FLASH_SPEC,
    DSV41_MQA_BLOCK_K,
    DSV41_MQA_DEFAULT_TOPK,
    DSV41_MQA_HEAD_DIM,
    DSV41_MQA_NUM_HEADS,
    DSV41_MQA_REGION_SIZE,
    DSV41_MQA_SLIDING_WINDOW,
    DSV41_O_GROUPS,
    DSV41_O_IN_FEATURES_PER_GROUP,
    DSV41_O_LORA_RANK,
    DeepseekV41ModelSpec,
    dsv41_build_window_topk_idxs,
    dsv41_grouped_wo_a_bf16,
    dsv41_grouped_wo_a_fp8,
    dsv41_grouped_wo_a_fp8_forward,
    dsv41_mqa_write_kv_cache,
    dsv41_mqa_write_window_ring_cache,
    dsv41_sparse_mqa_autograd,
    dsv41_sparse_mqa_forward_contiguous,
    dsv41_sparse_mqa_forward_paged,
    dsv41_sparse_mqa_forward_paged_dual,
    is_deepseek_v41_config,
    precompile_deepseek_v41_sparse_mqa_cute,
    resolve_deepseek_v41_spec,
)
from invariant_kernel.kernels.deepseek_v41 import sparse_mqa as _sparse_mqa_mod
from invariant_kernel.kernels.deepseek_v41.sparse_mqa import (
    _resolve_global_topk,
    _triton_sparse_mqa_backward,
)

_PKG_DIR = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/deepseek_v41"
_SPEC_PATH = _PKG_DIR / "spec.py"
_MQA_PATH = _PKG_DIR / "sparse_mqa.py"
_INIT_PATH = _PKG_DIR / "__init__.py"
_LOG2E = 1.4426950408889634


def _diff_bits_bf16(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == torch.float32 and b.dtype == torch.float32
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())


def _cosine_and_mae(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    mae = float((af - bf).abs().mean().item())
    an = float(af.norm().item())
    bn = float(bf.norm().item())
    if an == 0.0 and bn == 0.0:
        return 1.0, 0.0
    if an == 0.0 or bn == 0.0:
        return 0.0, mae
    cos = float(F.cosine_similarity(af, bf, dim=0).item())
    return cos, mae


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda", torch.cuda.current_device())


def _require_sm100() -> torch.device:
    dev = _require_cuda()
    if not is_sm100(dev):
        pytest.skip("SM100 CUDA required")
    return dev


def _oracle_sparse_mqa_fp64(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    sm_scale: float,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch FP64 reference (autograd-capable) for CSA2 Sparse MQA.

    Returns ``(out_fp64, lse_log2_fp64)`` where ``lse_log2`` is base-2 LSE including
    ``attn_sink`` (matching VeOmni ``dense_sparse_attn`` / ``tilelang_sparse_mla``).
    """
    q64 = q.to(torch.float64)
    kv64 = kv.to(torch.float64)
    sink64 = attn_sink.to(torch.float64)

    if q64.ndim == 4:
        bsz, s_q, num_heads, dim = q64.shape
        outs, lses = [], []
        for b in range(bsz):
            ob, lb = _oracle_sparse_mqa_fp64(
                q64[b], kv64[b], sink64, topk_idxs[b], sm_scale
            )
            outs.append(ob)
            lses.append(lb)
        return torch.stack(outs, dim=0), torch.stack(lses, dim=0)

    if kv64.ndim == 3 and kv64.shape[1] == 1:
        kv64 = kv64.squeeze(1)

    t_q, num_heads, dim = q64.shape
    t_kv = kv64.shape[0]
    k_sel = topk_idxs.shape[1]

    if cu_seqlens_q is None:
        cu_q_list = [0, t_q]
        cu_k_list = [0, t_kv]
    else:
        cu_q_list = cu_seqlens_q.cpu().tolist()
        cu_k_list = (cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k).cpu().tolist()

    outs_d, lses_d = [], []
    for doc_idx in range(len(cu_q_list) - 1):
        qs, qe = cu_q_list[doc_idx], cu_q_list[doc_idx + 1]
        ks, ke = cu_k_list[doc_idx], cu_k_list[doc_idx + 1]
        if qs == qe:
            continue
        k_len = ke - ks
        tk_doc = topk_idxs[qs:qe].to(torch.int64)
        valid = (tk_doc >= 0) & (tk_doc < k_len)
        g_idx = ks + tk_doc
        valid = valid & (g_idx >= 0) & (g_idx < t_kv)
        safe_g = torch.where(valid, g_idx, torch.zeros_like(g_idx)).clamp(0, max(t_kv - 1, 0))
        gathered_kv = kv64[safe_g]  # [T_doc, K_sel, D]

        scores = torch.einsum("thd,tkd->thk", q64[qs:qe], gathered_kv) * float(sm_scale)
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        sink_col = sink64.view(1, num_heads, 1).expand(qe - qs, num_heads, 1)
        aug = torch.cat([scores, sink_col], dim=-1)
        lse_nat = torch.logsumexp(aug, dim=-1)
        probs = torch.softmax(aug, dim=-1)[..., :k_sel]
        probs = probs.masked_fill(~valid.unsqueeze(1), 0.0)
        out_doc = torch.einsum("thk,tkd->thd", probs, gathered_kv)
        outs_d.append(out_doc)
        lses_d.append(lse_nat * _LOG2E)

    if not outs_d:
        return (
            torch.empty((0, num_heads, dim), device=q.device, dtype=torch.float64),
            torch.empty((0, num_heads), device=q.device, dtype=torch.float64),
        )
    return torch.cat(outs_d, dim=0), torch.cat(lses_d, dim=0)


def _build_shuffled_paged_cache(
    kv_list: list[torch.Tensor],
    *,
    block_size: int,
    seed: int = 77,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack KV sequences ``[T_i, 512]`` into a poisoned shuffled paged cache."""
    device = kv_list[0].device
    d_dim = int(kv_list[0].shape[1])
    b_cnt = len(kv_list)
    blks_per_req = [max(1, (int(kv.shape[0]) + block_size - 1) // block_size) for kv in kv_list]
    max_blocks = max(1, max(blks_per_req))
    total_blocks = sum(blks_per_req) + 7
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_blocks, generator=g, dtype=torch.int32).to(device)

    # Poison unused blocks with large values to catch any OOB read immediately.
    kv_cache = torch.full((total_blocks, block_size, d_dim), 9.75, device=device, dtype=torch.bfloat16)
    block_table = torch.full((b_cnt, max_blocks), -1, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([int(kv.shape[0]) for kv in kv_list], device=device, dtype=torch.int32)

    cursor = 0
    for b, kv_seq in enumerate(kv_list):
        n_tok = int(kv_seq.shape[0])
        n_blk = blks_per_req[b]
        req_blks = perm[cursor : cursor + n_blk]
        cursor += n_blk
        block_table[b, :n_blk] = req_blks
        if n_tok == 0:
            continue
        pos = torch.arange(n_tok, device=device, dtype=torch.int64)
        slots = req_blks[pos // block_size].to(torch.int64) * block_size + (pos % block_size)
        # Append a sentinel -1 slot with poisoned KV to verify skip safety.
        kv_padded = torch.cat(
            [kv_seq, torch.full((1, d_dim), -13.5, device=device, dtype=torch.bfloat16)],
            dim=0,
        )
        slots_padded = torch.cat([slots, torch.tensor([-1], device=device, dtype=torch.int64)])
        dsv41_mqa_write_kv_cache(kv_padded, kv_cache, slots_padded)
    return kv_cache, block_table, seq_lens


# ============================================================================
# 1. Pure-CPU Spec, Static Hygiene & Validation Contracts (`pytest --contract`)
# ============================================================================


@pytest.mark.contract
@pytest.mark.kernel
class TestDeepseekV41SpecContract:
    def test_frozen_config_constants_exact(self) -> None:
        s = DEEPSEEK_V41_FLASH_SPEC
        assert isinstance(s, DeepseekV41ModelSpec)
        assert s in ALL_DEEPSEEK_V41_SPECS
        assert s.vocab_size == 129280
        assert s.hidden_size == 5120
        assert s.moe_intermediate_size == 2304
        assert s.num_hidden_layers == 40
        assert s.num_attention_heads == 64
        assert s.num_key_value_heads == 1
        assert s.head_dim == 512
        assert s.qk_rope_head_dim == 64
        assert s.qk_nope_head_dim == 448
        assert s.q_lora_rank == 1280
        assert s.o_lora_rank == 1024
        assert s.o_groups == 8
        assert s.o_in_features_per_group == 4096
        assert s.swiglu_limit == 10.0
        assert s.rms_norm_eps == 1e-20
        assert s.sliding_window == 128
        assert s.compress_ratios == (0, 0) + (2,) * 18 + (1,) * 20
        assert len(s.compress_ratios) == 40
        assert s.kv_source_layer_ids == (2, 8, 14, 20)
        assert s.index_source_layer_ids == (2, 8, 14, 20, 24, 28, 32, 36)
        assert s.index_n_heads == 32
        assert s.index_head_dim == 128
        assert s.index_topk == 512
        assert s.candidate_source_layer_id == 20
        assert s.candidate_topk_blocks == 2048
        assert s.candidate_block_size == 8
        assert s.n_routed_experts == 384
        assert s.n_shared_experts == 1
        assert s.num_experts_per_tok == 6
        assert s.routed_scaling_factor == 1.5
        assert s.hc_mult == 4
        assert s.hc_sinkhorn_iters == 20
        assert s.hc_eps == 1e-6
        assert s.engram_layer_ids == (1, 14)
        assert s.engram_num_embeddings == (384006168, 384016682)
        assert s.engram_max_ngram_size == 4
        assert s.engram_vocab_size == 16000000
        assert s.engram_n_heads == 8
        assert s.engram_head_dim == 256
        assert s.engram_compressed_vocab_size == 99092
        assert s.vision_layers == 32
        assert s.vision_dim == 1024
        assert s.vision_heads == 16
        assert s.vision_inter == 2816
        assert s.patch_size == 14
        assert s.downsample_ratio == 3
        assert math.isclose(s.softmax_scale, 512.0**-0.5, rel_tol=0.0, abs_tol=1e-15)
        assert s.csa2_max_selected == 640
        assert DSV41_MQA_DEFAULT_TOPK == 640

    def test_layer_routing_and_resolve_spec(self) -> None:
        s = DEEPSEEK_V41_FLASH_SPEC
        assert s.compress_ratio_for_layer(0) == 0 and s.compress_ratio_for_layer(1) == 0
        assert s.compress_ratio_for_layer(2) == 2 and s.compress_ratio_for_layer(19) == 2
        assert s.compress_ratio_for_layer(20) == 1 and s.compress_ratio_for_layer(39) == 1
        assert s.is_kv_source(2) and s.is_kv_source(8) and s.is_kv_source(14) and s.is_kv_source(20)
        assert not s.is_kv_source(0) and not s.is_kv_source(3)
        assert s.is_index_source(2) and s.is_index_source(24) and s.is_index_source(36)
        assert not s.is_index_source(1) and not s.is_index_source(3)
        assert s.is_candidate_source(20) and not s.is_candidate_source(19)
        assert s.uses_candidates(21) and s.uses_candidates(39) and not s.uses_candidates(20)
        assert s.is_engram_layer(1) and s.is_engram_layer(14) and not s.is_engram_layer(0)
        assert s.local_heads(1) == 64 and s.local_heads(8) == 8
        assert s.local_o_groups(1) == 8 and s.local_o_groups(8) == 1

        cfg_ok = SimpleNamespace(
            model_type="deepseek_v41",
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=5120,
            head_dim=512,
            num_key_value_heads=1,
            o_groups=8,
        )
        assert is_deepseek_v41_config(cfg_ok)
        assert resolve_deepseek_v41_spec(cfg_ok) is DEEPSEEK_V41_FLASH_SPEC

        cfg_bad_dim = SimpleNamespace(model_type="deepseek_v41", hidden_size=5120, head_dim=256)
        with pytest.raises(ValueError, match="head_dim"):
            resolve_deepseek_v41_spec(cfg_bad_dim)

        cfg_bad_h = SimpleNamespace(model_type="deepseek_v41", hidden_size=4096)
        with pytest.raises(ValueError, match="hidden_size"):
            resolve_deepseek_v41_spec(cfg_bad_h)


@pytest.mark.contract
@pytest.mark.kernel
class TestDeepseekV41StaticHygieneContract:
    def test_acyclic_imports_and_zero_env_knobs(self) -> None:
        forbidden_modules = (
            "glm5",
            "qwen35",
            "qwen38",
            "gemma4",
            "inkling2",
            "integrations",
        )
        for path in (_SPEC_PATH, _MQA_PATH, _INIT_PATH):
            src = path.read_text(encoding="utf-8")
            assert "Copyright (c) 2026 ByteDance Ltd." in src
            assert "SPDX-License-Identifier: MIT" in src
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden_modules:
                        assert bad not in mod, f"{path.name} imports forbidden module {mod!r}"
                    if "common" in mod:
                        for alias in node.names:
                            assert not alias.name.startswith("_"), (
                                f"{path.name} imports private common attr {alias.name!r} from {mod!r}"
                            )
                elif isinstance(node, ast.Attribute):
                    if isinstance(node.value, ast.Name) and node.value.id == "os":
                        assert node.attr not in ("environ", "getenv"), (
                            f"{path.name} reads env var via os.{node.attr} (violates Decision 0011)"
                        )
                elif isinstance(node, ast.Constant) and isinstance(node.value, int):
                    assert node.value != 148, f"{path.name} hardcodes literal SM count 148"
                elif isinstance(node, ast.Call):
                    if (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "current_stream"
                        and len(node.args) == 0
                        and len(node.keywords) == 0
                    ):
                        raise AssertionError(f"{path.name} calls zero-arg current_stream()")

    def test_autograd_backward_device_and_reshape_safety(self) -> None:
        src = _MQA_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_MQA_PATH))
        bwd_count = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "backward":
                        bwd_count += 1
                        bwd_src = ast.get_source_segment(src, item) or ""
                        assert "torch.cuda.set_device(" in bwd_src, (
                            f"{node.name}.backward missing torch.cuda.set_device"
                        )
                        assert ".reshape(" in bwd_src, (
                            f"{node.name}.backward missing .reshape(...) for strided grad_output"
                        )
        assert bwd_count == 3, f"Expected 3 autograd backward methods, found {bwd_count}"


@pytest.mark.contract
@pytest.mark.kernel
class TestDeepseekV41CpuValidationAndWindowBuilder:
    def test_window_builder_cpu_packed_and_ring_left_aligned(self) -> None:
        # Realistic packed multi-doc 1D positions: doc0 length 135 [0..134], doc1 length 5 [0..4]
        pos_1d = torch.cat(
            [torch.arange(135, dtype=torch.int32), torch.arange(5, dtype=torch.int32)]
        )
        w_c = dsv41_build_window_topk_idxs(pos_1d, window_size=128, ring_mode=False)
        w_r = dsv41_build_window_topk_idxs(pos_1d, window_size=128, ring_mode=True)
        assert w_c.shape == (140, 128) and w_c.dtype == torch.int32
        assert w_c[0, 0].item() == 0 and (w_c[0, 1:] == -1).all()
        assert w_c[2, :3].tolist() == [0, 1, 2] and (w_c[2, 3:] == -1).all()
        assert w_c[127].tolist() == list(range(128))
        assert w_c[128].tolist() == list(range(1, 129))
        # Document boundary reset at token 135 (pos=0)
        assert w_c[135, 0].item() == 135 and (w_c[135, 1:] == -1).all()
        assert w_c[139, :5].tolist() == [135, 136, 137, 138, 139] and (w_c[139, 5:] == -1).all()
        # Ring mode wraps modulo 128 while staying left-aligned ascending
        assert w_r[0, 0].item() == 0 and (w_r[0, 1:] == -1).all()
        assert w_r[128, 0].item() == 1 and w_r[128, 127].item() == 0

        # 2D [B, S] decode & chunked prefill (pos > tok_local): must emit pos - w_len + 1 + j
        pos_2d = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int32)
        w_2d = dsv41_build_window_topk_idxs(pos_2d, window_size=4, ring_mode=False)
        assert w_2d.shape == (2, 3, 4)
        assert w_2d[1, 2].tolist() == [0, 1, 2, -1]

        pos_decode_2d = torch.tensor([[50], [200]], dtype=torch.int32)
        w_dec_2d = dsv41_build_window_topk_idxs(pos_decode_2d, window_size=4, ring_mode=False)
        assert w_dec_2d[0, 0].tolist() == [47, 48, 49, 50]
        assert w_dec_2d[1, 0].tolist() == [197, 198, 199, 200]

        # 1D doc_local=True for cu_seqlens / non-ring decode (pos > tok)
        pos_doc = torch.tensor([50, 200, 0, 1], dtype=torch.int32)
        w_dl = dsv41_build_window_topk_idxs(pos_doc, window_size=4, ring_mode=False, doc_local=True)
        assert w_dl[0].tolist() == [47, 48, 49, 50]
        assert w_dl[1].tolist() == [197, 198, 199, 200]
        assert w_dl[2].tolist() == [0, -1, -1, -1]
        assert w_dl[3].tolist() == [0, 1, -1, -1]

        # Empty T=0
        empty = dsv41_build_window_topk_idxs(torch.empty((0,), dtype=torch.int32))
        assert empty.shape == (0, 128)

        with pytest.raises(ValueError, match="window_size"):
            dsv41_build_window_topk_idxs(pos_1d, window_size=0)

    def test_cpu_tensors_fail_closed(self) -> None:
        q = torch.zeros((4, 8, 512), dtype=torch.bfloat16)
        kv = torch.zeros((16, 512), dtype=torch.bfloat16)
        sink = torch.zeros((8,), dtype=torch.float32)
        tk = torch.zeros((4, 128), dtype=torch.int32)
        with pytest.raises(ValueError, match="CUDA"):
            dsv41_sparse_mqa_forward_contiguous(q, kv, sink, tk)

        x = torch.zeros((4, 8, 4096), dtype=torch.bfloat16)
        w = torch.zeros((8, 1024, 4096), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="CUDA"):
            dsv41_grouped_wo_a_bf16(x, w)
        with pytest.raises(ValueError, match="CUDA"):
            dsv41_grouped_wo_a_fp8(x, w)
        with pytest.raises(ValueError, match="CUDA"):
            dsv41_mqa_write_kv_cache(kv, torch.zeros((2, 8, 512), dtype=torch.bfloat16), torch.zeros((16,), dtype=torch.int32))
        with pytest.raises(ValueError, match="CUDA"):
            dsv41_mqa_write_window_ring_cache(kv, torch.zeros((2, 128, 512), dtype=torch.bfloat16), torch.zeros((16,), dtype=torch.int32))


# ============================================================================
# 2. GPU Gate 1: 0-ULP Exactness (P == D == F, TP=1 == TP=8, +1, CUDA Graphs)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_window_topk_idxs_cuda_matches_cpu_exact() -> None:
    dev = _require_cuda()
    pos_cpu = torch.tensor(
        [0, 1, 2, 63, 64, 127, 128, 129, 513, 0, 1, 17, 128], dtype=torch.int32
    )
    pos_gpu = pos_cpu.to(dev)
    for ring_mode in (False, True):
        for doc_local in (False, True):
            for w_size in (17, 128, 129):
                ref = dsv41_build_window_topk_idxs(
                    pos_cpu, window_size=w_size, ring_mode=ring_mode, doc_local=doc_local
                )
                got = dsv41_build_window_topk_idxs(
                    pos_gpu, window_size=w_size, ring_mode=ring_mode, doc_local=doc_local
                )
                assert torch.equal(got.cpu(), ref)

    # Integration check: doc_local=True + cu_seqlens multi-doc packed forward matches per-doc 0-ULP
    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    doc_lens = [15, 19]
    q_docs = [torch.randn((l, 8, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4 for l in doc_lens]
    kv_docs = [torch.randn((l, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4 for l in doc_lens]
    sink = torch.randn((8,), device=dev, dtype=torch.float32) * 0.5
    pos_docs = [torch.arange(l, device=dev, dtype=torch.int32) for l in doc_lens]
    tk_packed_dl = dsv41_build_window_topk_idxs(torch.cat(pos_docs), window_size=128, doc_local=True)
    cu = torch.tensor([0, 15, 34], device=dev, dtype=torch.int32)
    out_vl = dsv41_sparse_mqa_forward_contiguous(
        torch.cat(q_docs, dim=0),
        torch.cat(kv_docs, dim=0),
        sink,
        tk_packed_dl,
        sm_scale=sm_scale,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
    )
    out_sep = torch.cat(
        [
            dsv41_sparse_mqa_forward_contiguous(
                qd, kvd, sink, dsv41_build_window_topk_idxs(pd, window_size=128, doc_local=True), sm_scale=sm_scale
            )
            for qd, kvd, pd in zip(q_docs, kv_docs, pos_docs)
        ],
        dim=0,
    )
    assert _diff_bits_bf16(out_vl, out_sep) == 0


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("block_size", [7, 13, 16, 64])
def test_mqa_cache_writers_shuffled_ring_and_cuda_graph(block_size: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(11 + block_size)
    kv = torch.randn((37, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16)
    n_blk = (37 + block_size - 1) // block_size + 3
    kv_cache = torch.full((n_blk, block_size, DSV41_MQA_HEAD_DIM), -5.0, device=dev, dtype=torch.bfloat16)
    perm = torch.randperm(n_blk, device=dev, dtype=torch.int32)
    pos = torch.arange(37, device=dev, dtype=torch.int64)
    slots = perm[pos // block_size].to(torch.int64) * block_size + (pos % block_size)

    # Capture in CUDA Graph and replay with fresh KV values
    kv_buf = kv.clone()
    dsv41_mqa_write_kv_cache(kv_buf, kv_cache, slots)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        dsv41_mqa_write_kv_cache(kv_buf, kv_cache, slots)
    kv_new = torch.randn_like(kv)
    kv_buf.copy_(kv_new)
    cg.replay()
    gathered = kv_cache.reshape(-1, DSV41_MQA_HEAD_DIM)[slots]
    assert _diff_bits_bf16(gathered, kv_new) == 0

    # Ring cache writer (step 1 writes pos=0,127,257,-1; step 2 wraps pos=128 over slot 0)
    ring = torch.zeros((4, 128, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16)
    pos_step1 = torch.tensor([0, 127, 257, -1], device=dev, dtype=torch.int32)
    req_step1 = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int32)
    kv_step1 = torch.randn((4, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16)
    dsv41_mqa_write_window_ring_cache(kv_step1, ring, pos_step1, req_step1)
    assert _diff_bits_bf16(ring[0, 0], kv_step1[0]) == 0
    assert _diff_bits_bf16(ring[1, 127], kv_step1[1]) == 0
    assert _diff_bits_bf16(ring[2, 257 % 128], kv_step1[2]) == 0
    assert (ring[3] == 0).all().item()  # negative pos skipped

    kv_step2 = torch.randn((1, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16)
    dsv41_mqa_write_window_ring_cache(
        kv_step2,
        ring,
        torch.tensor([128], device=dev, dtype=torch.int32),
        torch.tensor([0], device=dev, dtype=torch.int32),
    )
    assert _diff_bits_bf16(ring[0, 0], kv_step2[0]) == 0  # pos=128 overwrote pos=0 slot


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("k_sel", [17, 64, 65, 128, 129, 513, 640, 641])
def test_sparse_mqa_gate1_pdf_tp_batch_virtual_split_zero_ulp(k_sel: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(1000 + k_sel)
    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    t_q, t_kv, num_heads = 10, 800, DSV41_MQA_NUM_HEADS

    q = torch.randn((t_q, num_heads, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.45
    kv = torch.randn((t_kv, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.45
    sink = torch.randn((num_heads,), device=dev, dtype=torch.float32) * 1.2
    sink[0] = 25.0  # overflow guard: sink >> scores_max
    sink[7] = -20.0
    topk = torch.randint(0, t_kv, (t_q, k_sel), device=dev, dtype=torch.int32)
    topk[2, :] = -1  # all -1 row -> exact 0.0 output, exact finite lse
    if k_sel > 10:
        topk[5, 7:] = -1

    # 1. Contiguous reference (Split-KV when num_regions > 1)
    out_ref, lse_ref = dsv41_sparse_mqa_forward_contiguous(
        q, kv, sink, topk, sm_scale=sm_scale, return_lse=True
    )
    assert (out_ref[2] == 0).all().item(), "all -1 row must produce exact 0.0"
    assert torch.isfinite(lse_ref).all().item(), "LSE must be finite even on all -1 rows"
    expected_sink_lse = sink * _LOG2E
    assert (lse_ref[2] - expected_sink_lse).abs().max().item() < 1e-4

    # 2. Virtual-Split (T_q=200 > n_sm) == Split-KV (T_q=10)
    q_big = q.repeat(20, 1, 1).contiguous()
    tk_big = topk.repeat(20, 1).contiguous()
    out_virt, lse_virt = dsv41_sparse_mqa_forward_contiguous(
        q_big, kv, sink, tk_big, sm_scale=sm_scale, return_lse=True
    )
    assert _diff_bits_bf16(out_virt[:t_q], out_ref) == 0
    assert _diff_bits_f32(lse_virt[:t_q], lse_ref) == 0

    # 3. B=1 == B=N (row by row including all -1 and sink=25.0)
    for row_idx in (0, 2, 5, 9):
        o_1, l_1 = dsv41_sparse_mqa_forward_contiguous(
            q[row_idx : row_idx + 1],
            kv,
            sink,
            topk[row_idx : row_idx + 1],
            sm_scale=sm_scale,
            return_lse=True,
        )
        assert _diff_bits_bf16(o_1[0], out_ref[row_idx]) == 0
        assert _diff_bits_f32(l_1[0], lse_ref[row_idx]) == 0

    # 4. TP=1 (H=64) == TP=8 (H_local=8) across ALL 8 TP ranks
    for rank in range(8):
        h0, h1 = rank * 8, (rank + 1) * 8
        o_tp, l_tp = dsv41_sparse_mqa_forward_contiguous(
            q[:, h0:h1, :].contiguous(),
            kv,
            sink[h0:h1].contiguous(),
            topk,
            sm_scale=sm_scale,
            return_lse=True,
        )
        assert _diff_bits_bf16(o_tp, out_ref[:, h0:h1, :]) == 0
        assert _diff_bits_f32(l_tp, lse_ref[:, h0:h1]) == 0

    # 5. Shuffled Paged Decode (non-pow2 block_size=13) == Contiguous
    kv_cache, bt_1, sl_1 = _build_shuffled_paged_cache([kv], block_size=13, seed=k_sel)
    bt = bt_1.expand(t_q, -1).contiguous()
    sl = sl_1.expand(t_q).contiguous()
    out_p, lse_p = dsv41_sparse_mqa_forward_paged(
        q, kv_cache, bt, sl, sink, topk, sm_scale=sm_scale, return_lse=True
    )
    assert _diff_bits_bf16(out_p, out_ref) == 0
    assert _diff_bits_f32(lse_p, lse_ref) == 0


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_sparse_mqa_gate1_varlen_batched_chunked_and_dual_paged_zero_ulp() -> None:
    dev = _require_cuda()
    torch.manual_seed(2026)
    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    num_heads = 64

    # Packed multi-doc varlen vs per-doc contiguous vs chunked paged prefill (query_start_loc)
    doc_lens_q = [7, 13, 5]
    doc_lens_k = [200, 350, 180]
    k_sel = 640
    q_docs = [torch.randn((lq, num_heads, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4 for lq in doc_lens_q]
    kv_docs = [torch.randn((lk, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4 for lk in doc_lens_k]
    tk_docs = [torch.randint(0, lk, (lq, k_sel), device=dev, dtype=torch.int32) for lq, lk in zip(doc_lens_q, doc_lens_k)]
    tk_docs[1][4, :] = -1
    sink = torch.randn((num_heads,), device=dev, dtype=torch.float32) * 0.5

    ref_outs, ref_lses = [], []
    for qd, kvd, tkd in zip(q_docs, kv_docs, tk_docs):
        od, ld = dsv41_sparse_mqa_forward_contiguous(qd, kvd, sink, tkd, sm_scale=sm_scale, return_lse=True)
        ref_outs.append(od)
        ref_lses.append(ld)
    ref_out = torch.cat(ref_outs, dim=0)
    ref_lse = torch.cat(ref_lses, dim=0)

    cu_q = torch.tensor([0, 7, 20, 25], device=dev, dtype=torch.int32)
    cu_k = torch.tensor([0, 200, 550, 730], device=dev, dtype=torch.int32)
    out_vl, lse_vl = dsv41_sparse_mqa_forward_contiguous(
        torch.cat(q_docs, dim=0),
        torch.cat(kv_docs, dim=0),
        sink,
        torch.cat(tk_docs, dim=0),
        sm_scale=sm_scale,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        return_lse=True,
    )
    assert _diff_bits_bf16(out_vl, ref_out) == 0
    assert _diff_bits_f32(lse_vl, ref_lse) == 0

    # Chunked paged prefill with query_start_loc
    kv_cache, bt, sl = _build_shuffled_paged_cache(kv_docs, block_size=16, seed=99)
    out_cp, lse_cp = dsv41_sparse_mqa_forward_paged(
        torch.cat(q_docs, dim=0),
        kv_cache,
        bt,
        sl,
        sink,
        torch.cat(tk_docs, dim=0),
        sm_scale=sm_scale,
        query_start_loc=cu_q,
        return_lse=True,
    )
    assert _diff_bits_bf16(out_cp, ref_out) == 0
    assert _diff_bits_f32(lse_cp, ref_lse) == 0

    # 4D batched [B=3, S_q=5, H, D] vs per-batch contiguous
    q4 = torch.randn((3, 5, 8, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4
    kv4 = torch.randn((3, 256, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4
    tk4 = torch.randint(0, 256, (3, 5, 129), device=dev, dtype=torch.int32)
    sink8 = sink[:8].contiguous()
    o4, l4 = dsv41_sparse_mqa_forward_contiguous(q4, kv4, sink8, tk4, sm_scale=sm_scale, return_lse=True)
    for b in range(3):
        ob, lb = dsv41_sparse_mqa_forward_contiguous(q4[b], kv4[b], sink8, tk4[b], sm_scale=sm_scale, return_lse=True)
        assert _diff_bits_bf16(o4[b], ob) == 0
        assert _diff_bits_f32(l4[b], lb) == 0

    # Dual-pool Window + Compressed Paged Decode == Contiguous (both H=64 and H=8)
    win_kv = kv_docs[0]
    cmp_kv = kv_docs[1]
    full_kv = torch.cat([win_kv, cmp_kv], dim=0)
    tk_dual = torch.empty((7, 640), device=dev, dtype=torch.int32)
    tk_dual[:, :128] = torch.randint(0, win_kv.shape[0], (7, 128), device=dev, dtype=torch.int32)
    tk_dual[:, 128:] = torch.randint(win_kv.shape[0], full_kv.shape[0], (7, 512), device=dev, dtype=torch.int32)
    tk_dual[1, 33:128] = -1
    tk_dual[3, :] = -1
    w_cache, w_bt1, w_sl1 = _build_shuffled_paged_cache([win_kv], block_size=16, seed=11)
    c_cache, c_bt1, c_sl1 = _build_shuffled_paged_cache([cmp_kv], block_size=13, seed=22)

    for h_cur in (64, 8):
        q_cur = q_docs[0][:, :h_cur, :].contiguous()
        s_cur = sink[:h_cur].contiguous()
        o_dref, l_dref = dsv41_sparse_mqa_forward_contiguous(
            q_cur, full_kv, s_cur, tk_dual, sm_scale=sm_scale, return_lse=True
        )
        o_dual, l_dual = dsv41_sparse_mqa_forward_paged_dual(
            q_cur,
            w_cache,
            w_bt1.expand(7, -1).contiguous(),
            w_sl1.expand(7).contiguous(),
            c_cache,
            c_bt1.expand(7, -1).contiguous(),
            c_sl1.expand(7).contiguous(),
            s_cur,
            tk_dual,
            win_k_slots=128,
            win_idx_offset=win_kv.shape[0],
            sm_scale=sm_scale,
            return_lse=True,
        )
        assert _diff_bits_bf16(o_dual, o_dref) == 0
        assert _diff_bits_f32(l_dual, l_dref) == 0

    # Dual-pool paged with query_start_loc (paged_mode == 2, multi-request chunked prefill)
    w_docs = [kv_docs[0][:100], kv_docs[2][:90]]
    c_docs = [kv_docs[1][:150], kv_docs[1][150:310]]
    w_c2, w_bt2, w_sl2 = _build_shuffled_paged_cache(w_docs, block_size=16, seed=31)
    c_c2, c_bt2, c_sl2 = _build_shuffled_paged_cache(c_docs, block_size=13, seed=32)
    q_chunk = torch.cat([q_docs[0][:5], q_docs[2][:4]], dim=0).contiguous()
    qsl2 = torch.tensor([0, 5, 9], device=dev, dtype=torch.int32)
    tk_r0 = torch.cat(
        [
            torch.randint(0, 100, (5, 128), device=dev, dtype=torch.int32),
            torch.randint(100, 250, (5, 512), device=dev, dtype=torch.int32),
        ],
        dim=1,
    )
    tk_r1 = torch.cat(
        [
            torch.randint(0, 90, (4, 128), device=dev, dtype=torch.int32),
            torch.randint(100, 260, (4, 512), device=dev, dtype=torch.int32),
        ],
        dim=1,
    )
    o_d2, l_d2 = dsv41_sparse_mqa_forward_paged_dual(
        q_chunk,
        w_c2,
        w_bt2,
        w_sl2,
        c_c2,
        c_bt2,
        c_sl2,
        sink,
        torch.cat([tk_r0, tk_r1], dim=0),
        win_k_slots=128,
        win_idx_offset=100,
        sm_scale=sm_scale,
        query_start_loc=qsl2,
        return_lse=True,
    )
    ref_r0, lref_r0 = dsv41_sparse_mqa_forward_contiguous(
        q_docs[0][:5], torch.cat([w_docs[0], c_docs[0]], dim=0), sink, tk_r0, sm_scale=sm_scale, return_lse=True
    )
    tk_r1_contig = torch.cat([tk_r1[:, :128], tk_r1[:, 128:] - 10], dim=1)
    ref_r1, lref_r1 = dsv41_sparse_mqa_forward_contiguous(
        q_docs[2][:4], torch.cat([w_docs[1], c_docs[1]], dim=0), sink, tk_r1_contig, sm_scale=sm_scale, return_lse=True
    )
    assert _diff_bits_bf16(o_d2, torch.cat([ref_r0, ref_r1], dim=0)) == 0
    assert _diff_bits_f32(l_d2, torch.cat([lref_r0, lref_r1], dim=0)) == 0

    # Asymmetric validation: win_bs <= 0 fails closed; empty win_block_table falls back safely
    empty_w_cache = torch.empty((2, 0, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="block_size"):
        dsv41_sparse_mqa_forward_paged_dual(
            q_chunk,
            empty_w_cache,
            w_bt2,
            w_sl2,
            c_c2,
            c_bt2,
            c_sl2,
            sink,
            torch.cat([tk_r0, tk_r1], dim=0),
            win_k_slots=128,
            query_start_loc=qsl2,
        )
    empty_wbt = torch.empty((2, 0), device=dev, dtype=torch.int32)
    o_ewbt = dsv41_sparse_mqa_forward_paged_dual(
        q_chunk,
        w_c2,
        empty_wbt,
        torch.zeros((2,), device=dev, dtype=torch.int32),
        c_c2,
        c_bt2,
        c_sl2,
        sink,
        torch.cat([tk_r0, tk_r1], dim=0),
        win_k_slots=128,
        win_idx_offset=100,
        sm_scale=sm_scale,
        query_start_loc=qsl2,
    )
    assert o_ewbt.shape == q_chunk.shape and torch.isfinite(o_ewbt).all().item()


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("num_heads", [8, 64])
def test_sparse_mqa_gate1_cuda_graph_changed_input_replay(num_heads: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(3030 + num_heads)
    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    bsz, t_kv = 8, 512
    kv_a = torch.randn((t_kv, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4
    kv_cache, bt1, sl1 = _build_shuffled_paged_cache([kv_a], block_size=16, seed=7)
    bt = bt1.expand(bsz, -1).contiguous()
    sl = sl1.expand(bsz).contiguous()

    q_buf = torch.randn((bsz, num_heads, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4
    sink_buf = torch.randn((num_heads,), device=dev, dtype=torch.float32) * 0.5
    tk_buf = torch.randint(0, t_kv, (bsz, 640), device=dev, dtype=torch.int32)

    # Warmup before capture
    for _ in range(3):
        dsv41_sparse_mqa_forward_paged(
            q_buf, kv_cache, bt, sl, sink_buf, tk_buf, sm_scale=sm_scale, return_lse=True
        )
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out_cg, lse_cg = dsv41_sparse_mqa_forward_paged(
            q_buf, kv_cache, bt, sl, sink_buf, tk_buf, sm_scale=sm_scale, return_lse=True
        )

    # Mutate ALL inputs including topk_idxs and attn_sink, then replay
    q_new = torch.randn_like(q_buf) * 0.6
    sink_new = torch.randn_like(sink_buf) * 1.5
    tk_new = torch.randint(0, t_kv, (bsz, 640), device=dev, dtype=torch.int32)
    tk_new[1, :] = -1
    q_buf.copy_(q_new)
    sink_buf.copy_(sink_new)
    tk_buf.copy_(tk_new)
    cg.replay()

    out_eager, lse_eager = dsv41_sparse_mqa_forward_paged(
        q_new, kv_cache, bt, sl, sink_new, tk_new, sm_scale=sm_scale, return_lse=True
    )
    assert _diff_bits_bf16(out_cg, out_eager) == 0
    assert _diff_bits_f32(lse_cg, lse_eager) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
@pytest.mark.gate1
def test_sparse_mqa_gate1_sm100_plus1_route_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify +1 lengths run strictly on native SM100 CuTe tcgen05 (no Triton fallback)."""
    dev = _require_sm100()

    def _forbid_triton(*args, **kwargs):
        raise AssertionError("Unexpected Triton fallback on SM100 +1 length!")

    monkeypatch.setattr(_sparse_mqa_mod, "_dsv41_sparse_mqa_triton_virtual_kernel", _forbid_triton)
    monkeypatch.setattr(_sparse_mqa_mod, "_dsv41_grouped_wo_a_bf16_triton_kernel", _forbid_triton)

    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    for h_cur in (8, 64):
        for t_q, k_sel in ((193, 129), (513, 641)):
            q = torch.randn((t_q, h_cur, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.3
            kv = torch.randn((1025, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.3
            sink = torch.randn((h_cur,), device=dev, dtype=torch.float32) * 0.5
            tk = torch.randint(0, 1025, (t_q, k_sel), device=dev, dtype=torch.int32)
            out, lse = dsv41_sparse_mqa_forward_contiguous(
                q, kv, sink, tk, sm_scale=sm_scale, return_lse=True
            )
            assert out.shape == (t_q, h_cur, DSV41_MQA_HEAD_DIM)
            assert torch.isfinite(lse).all().item()

    # Grouped wo_a BF16 +1 lengths & non-contiguous/transposed weight stay on SM100 CuTe (0-ULP)
    w = torch.randn((DSV41_O_GROUPS, DSV41_O_LORA_RANK, DSV41_O_IN_FEATURES_PER_GROUP), device=dev, dtype=torch.bfloat16) * 0.05
    w_noncontig = w.transpose(1, 2).contiguous().transpose(1, 2)
    assert w_noncontig.stride(2) != 1
    for t_q in (1, 17, 65, 193, 513):
        x = torch.randn((t_q, DSV41_O_GROUPS, DSV41_O_IN_FEATURES_PER_GROUP), device=dev, dtype=torch.bfloat16) * 0.3
        y = dsv41_grouped_wo_a_bf16(x, w)
        y_nc = dsv41_grouped_wo_a_bf16(x, w_noncontig)
        assert y.shape == (t_q, DSV41_O_GROUPS, DSV41_O_LORA_RANK)
        assert _diff_bits_bf16(y_nc, y) == 0


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
def test_grouped_wo_a_bf16_and_fp8_gate1_zero_ulp() -> None:
    dev = _require_cuda()
    torch.manual_seed(4040)
    g_dim, n_dim, k_dim = DSV41_O_GROUPS, DSV41_O_LORA_RANK, DSV41_O_IN_FEATURES_PER_GROUP
    w_3d = torch.randn((g_dim, n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.05
    w_2d = w_3d.reshape(g_dim * n_dim, k_dim).contiguous()
    x_big = torch.randn((2049, g_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.4

    # BF16: T=1..2049 (Lean + QuACK q128 + QuACK q256_c22) & G=8 == G=1 & 2D == 3D weight
    y_bf16_ref = dsv41_grouped_wo_a_bf16(x_big, w_3d)
    assert _diff_bits_bf16(dsv41_grouped_wo_a_bf16(x_big[:17], w_2d), y_bf16_ref[:17]) == 0
    for t_sub in (1, 17, 65, 129, 513, 2049):
        y_t = dsv41_grouped_wo_a_bf16(x_big[:t_sub].contiguous(), w_3d)
        assert _diff_bits_bf16(y_t, y_bf16_ref[:t_sub]) == 0
        for g in range(g_dim):
            y_g1 = dsv41_grouped_wo_a_bf16(
                x_big[:t_sub, g : g + 1, :].contiguous(), w_3d[g : g + 1].contiguous()
            )
            assert _diff_bits_bf16(y_g1[:, 0, :], y_bf16_ref[:t_sub, g, :]) == 0

    # FP8 1x128/128x128 UE8M0 (SM100)
    if is_sm100(dev):
        wq_3d, ws_3d = fp8_quantize_weight_128x128(w_3d, use_ue8m0=True, transform_for_deepgemm=True)
        y_fp8_ref = dsv41_grouped_wo_a_fp8(x_big, w_3d)
        assert _diff_bits_bf16(dsv41_grouped_wo_a_fp8(x_big[:17], w_2d), y_fp8_ref[:17]) == 0
        assert _diff_bits_bf16(dsv41_grouped_wo_a_fp8_forward(x_big[:17], wq_3d, ws_3d), y_fp8_ref[:17]) == 0
        # Row-major w_scale auto-normalization safety
        assert _diff_bits_bf16(dsv41_grouped_wo_a_fp8_forward(x_big[:17], wq_3d, ws_3d.contiguous()), y_fp8_ref[:17]) == 0

        for t_sub in (1, 17, 65, 128, 513, 2049):
            y_t = dsv41_grouped_wo_a_fp8_forward(x_big[:t_sub].contiguous(), wq_3d, ws_3d)
            assert _diff_bits_bf16(y_t, y_fp8_ref[:t_sub]) == 0
            for g in range(g_dim):
                y_g1 = dsv41_grouped_wo_a_fp8_forward(
                    x_big[:t_sub, g : g + 1, :].contiguous(),
                    wq_3d[g : g + 1],
                    ws_3d[g : g + 1],
                )
                assert _diff_bits_bf16(y_g1[:, 0, :], y_fp8_ref[:t_sub, g, :]) == 0

        # CUDA Graph changed-input replay for FP8 (G=8 & G=1) and BF16
        for g_cur in (8, 1):
            xb = torch.randn((19, g_cur, k_dim), device=dev, dtype=torch.bfloat16) * 0.4
            wq_g, ws_g = wq_3d[:g_cur], ws_3d[:g_cur]
            for _ in range(3):
                dsv41_grouped_wo_a_fp8_forward(xb, wq_g, ws_g)
                dsv41_grouped_wo_a_bf16(xb, w_3d[:g_cur])
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                yf_cg = dsv41_grouped_wo_a_fp8_forward(xb, wq_g, ws_g)
                yb_cg = dsv41_grouped_wo_a_bf16(xb, w_3d[:g_cur])
            x_new = torch.randn_like(xb) * 0.7
            xb.copy_(x_new)
            cg.replay()
            assert _diff_bits_bf16(yf_cg, dsv41_grouped_wo_a_fp8_forward(x_new, wq_g, ws_g)) == 0
            assert _diff_bits_bf16(yb_cg, dsv41_grouped_wo_a_bf16(x_new, w_3d[:g_cur])) == 0

        # Fail closed on non-UE8M0
        with pytest.raises(ValueError, match="UE8M0"):
            dsv41_grouped_wo_a_fp8(x_big[:4], w_3d, use_ue8m0=False)


# ============================================================================
# 3. GPU Gate 2: Independent FP64 Oracle Fidelity & Autograd Gradchecks
# ============================================================================


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
def test_sparse_mqa_gate2_forward_oracle_and_negative_control() -> None:
    dev = _require_cuda()
    torch.manual_seed(5050)
    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    q = torch.randn((23, 64, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4
    kv = torch.randn((700, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4
    sink = torch.randn((64,), device=dev, dtype=torch.float32) * 0.8
    topk = torch.randint(0, 700, (23, 640), device=dev, dtype=torch.int32)
    topk[4, :] = -1
    topk[9, 50:] = -1

    out, lse = dsv41_sparse_mqa_forward_contiguous(q, kv, sink, topk, sm_scale=sm_scale, return_lse=True)
    o_ref, lse_ref = _oracle_sparse_mqa_fp64(q, kv, sink, topk, sm_scale)

    cos_o, mae_o = _cosine_and_mae(out, o_ref)
    cos_l, mae_l = _cosine_and_mae(lse, lse_ref)
    assert cos_o > 0.9999 and mae_o < 2e-3
    assert cos_l > 0.9999 and mae_l < 1e-3

    # Negative controls: corrupted topk_idxs and corrupted attn_sink must fail threshold
    topk_bad = topk.clone()
    topk_bad[:, :64] = -1
    out_bad, _ = dsv41_sparse_mqa_forward_contiguous(q, kv, sink, topk_bad, sm_scale=sm_scale, return_lse=True)
    cos_bad, _ = _cosine_and_mae(out_bad, o_ref)
    assert cos_bad < 0.99, f"Negative control (corrupted topk) unexpectedly matched: cos={cos_bad}"

    sink_bad = sink + 4.0
    _, lse_bad = dsv41_sparse_mqa_forward_contiguous(q, kv, sink_bad, topk, sm_scale=sm_scale, return_lse=True)
    _, mae_l_bad = _cosine_and_mae(lse_bad, lse_ref)
    assert mae_l_bad > 0.1, f"Negative control (perturbed sink) unexpectedly matched: mae={mae_l_bad}"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
@pytest.mark.parametrize("num_heads,k_sel", [(64, 128), (64, 640), (8, 129), (8, 640)])
def test_sparse_mqa_gate2_backward_gradcheck(num_heads: int, k_sel: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(6000 + num_heads * 10 + k_sel)
    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale
    t_q, t_kv = 29, 768

    q = (torch.randn((t_q, num_heads, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    kv = (torch.randn((t_kv, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    sink = (torch.randn((num_heads,), device=dev, dtype=torch.float32) * 0.6).requires_grad_(True)
    topk = torch.randint(0, t_kv, (t_q, k_sel), device=dev, dtype=torch.int32)
    topk[3, :] = -1
    topk[11, 37:] = -1

    # Strided non-contiguous dout with poisoned odd columns to test backward .reshape() safety
    dout_wide = torch.randn((t_q, num_heads, DSV41_MQA_HEAD_DIM * 2), device=dev, dtype=torch.bfloat16) * 0.5
    dout_wide[:, :, 1::2] = 77.0  # poison odd columns
    dout = dout_wide[:, :, ::2]
    assert not dout.is_contiguous()

    out, lse = dsv41_sparse_mqa_autograd(q, kv, sink, topk, sm_scale=sm_scale, return_lse=True)
    assert not lse.requires_grad
    out.backward(dout)

    q64 = q.detach().to(torch.float64).requires_grad_(True)
    kv64 = kv.detach().to(torch.float64).requires_grad_(True)
    sink64 = sink.detach().to(torch.float64).requires_grad_(True)
    o64, _ = _oracle_sparse_mqa_fp64(q64, kv64, sink64, topk, sm_scale)
    o64.backward(dout.contiguous().to(torch.float64))

    assert torch.isfinite(q.grad).all() and (q.grad[3] == 0).all()
    assert torch.isfinite(kv.grad).all() and torch.isfinite(sink.grad).all()

    cos_dq, mae_dq = _cosine_and_mae(q.grad, q64.grad)
    cos_dkv, mae_dkv = _cosine_and_mae(kv.grad, kv64.grad)
    cos_ds, mae_ds = _cosine_and_mae(sink.grad, sink64.grad)
    assert cos_dq > 0.995 and mae_dq < 5e-3, f"dQ gradcheck failed: cos={cos_dq}, mae={mae_dq}"
    assert cos_dkv > 0.995 and mae_dkv < 5e-3, f"dKV gradcheck failed: cos={cos_dkv}, mae={mae_dkv}"
    assert cos_ds > 0.999 and mae_ds < 5e-3, f"dSink gradcheck failed: cos={cos_ds}, mae={mae_ds}"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
def test_sparse_mqa_gate2_backward_varlen_batched_partial_and_triton_fallback() -> None:
    dev = _require_cuda()
    torch.manual_seed(7070)
    sm_scale = DEEPSEEK_V41_FLASH_SPEC.softmax_scale

    # 1. Packed multi-doc varlen gradcheck
    cu_q = torch.tensor([0, 9, 21], device=dev, dtype=torch.int32)
    cu_k = torch.tensor([0, 150, 400], device=dev, dtype=torch.int32)
    q = (torch.randn((21, 16, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    kv = (torch.randn((400, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    sink = (torch.randn((16,), device=dev, dtype=torch.float32) * 0.5).requires_grad_(True)
    tk = torch.cat(
        [
            torch.randint(0, 150, (9, 128), device=dev, dtype=torch.int32),
            torch.randint(0, 250, (12, 128), device=dev, dtype=torch.int32),
        ],
        dim=0,
    )
    dout = torch.randn_like(q) * 0.4
    out = dsv41_sparse_mqa_autograd(q, kv, sink, tk, sm_scale=sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k)
    out.backward(dout)

    q64 = q.detach().double().requires_grad_(True)
    kv64 = kv.detach().double().requires_grad_(True)
    sink64 = sink.detach().double().requires_grad_(True)
    o64, _ = _oracle_sparse_mqa_fp64(q64, kv64, sink64, tk, sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k)
    o64.backward(dout.double())

    assert _cosine_and_mae(q.grad, q64.grad)[0] > 0.995
    assert _cosine_and_mae(kv.grad, kv64.grad)[0] > 0.995
    assert _cosine_and_mae(sink.grad, sink64.grad)[0] > 0.999

    # 2. Partial requires_grad: attn_sink-only & q-only on 4D batched input
    q4 = (torch.randn((2, 7, 8, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(False)
    kv4 = (torch.randn((2, 128, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(False)
    s4 = (torch.randn((8,), device=dev, dtype=torch.float32) * 0.5).requires_grad_(True)
    tk4 = torch.randint(0, 128, (2, 7, 64), device=dev, dtype=torch.int32)
    dout4 = torch.randn_like(q4) * 0.4
    dsv41_sparse_mqa_autograd(q4, kv4, s4, tk4, sm_scale=sm_scale).backward(dout4)
    s4_64 = s4.detach().double().requires_grad_(True)
    o4_64, _ = _oracle_sparse_mqa_fp64(q4.double(), kv4.double(), s4_64, tk4, sm_scale)
    o4_64.backward(dout4.double())
    assert _cosine_and_mae(s4.grad, s4_64.grad)[0] > 0.999

    # 3. Direct Triton BF16 backward fallback test (non-SM100 / H>64 path)
    out_v, lse_v = dsv41_sparse_mqa_forward_contiguous(
        q.detach(), kv.detach(), sink.detach(), tk, sm_scale=sm_scale, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, return_lse=True
    )
    g_topk = _resolve_global_topk(tk, kv.shape[0], cu_q, cu_k, 0, 0)
    dq_tr, dkv_tr, ds_tr = _triton_sparse_mqa_backward(
        q.detach(),
        kv.detach(),
        sink.detach(),
        out_v,
        dout,
        lse_v,
        g_topk,
        sm_scale,
        need_dq=True,
        need_dkv=True,
        need_dsink=True,
    )
    assert _cosine_and_mae(dq_tr, q64.grad)[0] > 0.9999
    assert _cosine_and_mae(dkv_tr, kv64.grad)[0] > 0.9999
    assert _cosine_and_mae(ds_tr, sink64.grad)[0] > 0.9999

    # 4. Official attn_sink = -1e30 init (disabled sink) across active + all-(-1) rows in Fwd + Bwd
    q_s = (torch.randn((12, 16, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    kv_s = (torch.randn((160, DSV41_MQA_HEAD_DIM), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    sink_neg = torch.full((16,), -1e30, device=dev, dtype=torch.float32, requires_grad=True)
    tk_s = torch.randint(0, 160, (12, 128), device=dev, dtype=torch.int32)
    tk_s[2, :] = -1  # all -1 row
    dout_s = torch.randn_like(q_s) * 0.4
    out_s, lse_s = dsv41_sparse_mqa_autograd(q_s, kv_s, sink_neg, tk_s, sm_scale=sm_scale, return_lse=True)
    assert torch.isfinite(out_s).all() and (out_s[2] == 0).all()
    assert torch.isfinite(lse_s).all()
    out_s.backward(dout_s)
    assert torch.isfinite(q_s.grad).all() and (q_s.grad[2] == 0).all()
    assert torch.isfinite(kv_s.grad).all()
    assert torch.isfinite(sink_neg.grad).all() and (sink_neg.grad == 0).all()

    q_s64 = q_s.detach().double().requires_grad_(True)
    kv_s64 = kv_s.detach().double().requires_grad_(True)
    o_s64, _ = _oracle_sparse_mqa_fp64(q_s64, kv_s64, sink_neg.detach().double(), tk_s, sm_scale)
    o_s64.backward(dout_s.double())
    assert _cosine_and_mae(out_s, o_s64)[0] > 0.9999
    assert _cosine_and_mae(q_s.grad, q_s64.grad)[0] > 0.995
    assert _cosine_and_mae(kv_s.grad, kv_s64.grad)[0] > 0.995


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate2
def test_grouped_wo_a_gate2_bf16_and_fp8_gradcheck() -> None:
    dev = _require_cuda()
    torch.manual_seed(8080)
    t_dim, g_dim, n_dim, k_dim = 23, DSV41_O_GROUPS, DSV41_O_LORA_RANK, DSV41_O_IN_FEATURES_PER_GROUP
    x0 = torch.randn((t_dim, g_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.35
    w0 = torch.randn((g_dim, n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.05

    # Strided non-contiguous dy with poisoned odd columns
    dy_wide = torch.randn((t_dim, g_dim, n_dim * 2), device=dev, dtype=torch.bfloat16) * 0.4
    dy_wide[:, :, 1::2] = -55.0
    dy = dy_wide[:, :, ::2]
    assert not dy.is_contiguous()

    x64 = x0.double().requires_grad_(True)
    w64 = w0.double().requires_grad_(True)
    y64 = torch.einsum("tgk,gnk->tgn", x64, w64)
    y64.backward(dy.contiguous().double())

    # 1. BF16 autograd (3D & 2D weight)
    x_bf = x0.clone().requires_grad_(True)
    w_bf = w0.clone().requires_grad_(True)
    y_bf = dsv41_grouped_wo_a_bf16(x_bf, w_bf)
    y_bf.backward(dy)
    assert _cosine_and_mae(y_bf, y64)[0] > 0.9999
    assert _cosine_and_mae(x_bf.grad, x64.grad)[0] > 0.9999
    assert _cosine_and_mae(w_bf.grad, w64.grad)[0] > 0.9999

    # 2. FP8 autograd (STE BF16 bwd & Pure-FP8 bwd) on SM100
    if is_sm100(dev):
        from invariant_kernel.kernels.common.fp8.backward import sm100_fp8_linear_backward

        for fp8_bwd in (False, True):
            x_f8 = x0.clone().requires_grad_(True)
            w_f8 = w0.reshape(g_dim * n_dim, k_dim).clone().requires_grad_(True)
            y_f8 = dsv41_grouped_wo_a_fp8(x_f8, w_f8, fp8_backward=fp8_bwd)
            y_f8.backward(dy)
            assert _cosine_and_mae(y_f8, y64)[0] > 0.998
            min_cos = 0.995 if fp8_bwd else 0.9999
            assert _cosine_and_mae(x_f8.grad, x64.grad)[0] > min_cos
            assert _cosine_and_mae(w_f8.grad.reshape(g_dim, n_dim, k_dim), w64.grad)[0] > min_cos

        # Exact 0-ULP parity of Pure-FP8 grouped wo_a backward vs per-group oracle
        # across G={1, 8}, +1 token count, and partial requires_grad combinations.
        # Note: G > 1 executes single-launch grouped SM100 FP8 for all T >= 1, whereas
        # G == 1 delegates to sm100_fp8_linear_backward's standard shape threshold.
        for g_test in (1, g_dim):
            t_test = 129
            xg0 = torch.randn((t_test, g_test, k_dim), device=dev, dtype=torch.bfloat16) * 0.35
            wg0 = torch.randn((g_test, n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.05
            dy_test = torch.randn((t_test, g_test, n_dim), device=dev, dtype=torch.bfloat16) * 0.4
            dx_ref = torch.empty_like(xg0)
            dw_ref = torch.empty_like(wg0)
            for g_i in range(g_test):
                gx_ref, gw_ref = sm100_fp8_linear_backward(
                    dy_test[:, g_i, :].contiguous(),
                    xg0[:, g_i, :].contiguous(),
                    wg0[g_i],
                    need_x=True,
                    need_w=True,
                    force_fp8=(g_test > 1),
                )
                dx_ref[:, g_i, :] = gx_ref
                dw_ref[g_i] = gw_ref
            for req_x, req_w in ((True, True), (True, False), (False, True)):
                for use_nc_dy in (False, True):
                    dy_in = dy_test
                    if use_nc_dy:
                        dy_w = torch.empty(
                            (t_test, g_test, n_dim * 2), device=dev, dtype=torch.bfloat16
                        )
                        dy_w[:, :, 1::2] = -33.0
                        dy_w[:, :, ::2] = dy_test
                        dy_in = dy_w[:, :, ::2]
                        assert not dy_in.is_contiguous()
                    xg = xg0.clone().requires_grad_(req_x)
                    wg = wg0.clone().requires_grad_(req_w)
                    yg = dsv41_grouped_wo_a_fp8(xg, wg, n_groups=g_test, fp8_backward=True)
                    yg.backward(dy_in)
                    if req_x:
                        assert xg.grad is not None and _diff_bits_bf16(xg.grad, dx_ref) == 0
                    if req_w:
                        assert wg.grad is not None and _diff_bits_bf16(wg.grad, dw_ref) == 0

        # Cross-device fallback safety for _dsv41_strided_row_copy (must not launch Triton across devices)
        src_cpu = torch.randn((7, 64), dtype=torch.bfloat16)
        dst_gpu = torch.empty((7, 64), device=dev, dtype=torch.bfloat16)
        _sparse_mqa_mod._dsv41_strided_row_copy(src_cpu, dst_gpu)
        assert _diff_bits_bf16(dst_gpu.cpu(), src_cpu) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.kernel
def test_precompile_deepseek_v41_sparse_mqa_cute() -> None:
    dev = _require_sm100()
    info = precompile_deepseek_v41_sparse_mqa_cute(dev)
    kernels = set(info["kernels"])
    assert "mqa_fwd_m0_s0_hh0" in kernels
    assert "mqa_fwd_m2_s1_hh1" in kernels
    assert "mqa_merge" in kernels
    assert "mqa_bwd_fp8" in kernels
    assert "woa_lean_8" in kernels
    assert "woa_quack_q256_c22" in kernels
    assert "woa_fp8_tquant" in kernels
    assert "woa_untranspose" in kernels
