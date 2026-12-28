# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for Wave 2C shared kernel cores in ``kernels/common/``.

Covers:
1. ``kernels/common/checkpoint_frame.py`` (Pass-1 / Pass-2 phase & frame identity
   and delegation from ``ep_all2all``, ``glm5/sparse_mla``, ``deepseek_v41/router_rope``).
2. ``kernels/common/fp8/mxfp8.py`` (``dequantize_fp8_2d_blockwise_to_bf16`` and
   ``dequantize_mxfp4_1x32_to_bf16`` against independent pure-PyTorch bit-level
   oracles, including non-contiguous scales, ``int8``/``uint8`` nibbles, ``is_meta``,
   and ``torch.inference_mode(True)`` LUT safety).
3. ``kernels/common/ep_tree.py`` (shared row-parallel BF16 tree delegation across
   both DeepSeek-V4.1 and GLM-5 wrappers, including CPU binary-tree fallback).
4. ``kernels/common/linear/fp32_splitk.py`` & ``kernels/common/dist_p2p.py``
   (public API exports, ``do_not_specialize`` outer-dim-only hygiene, and absence
   of cloned private Triton kernels in model packages).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.utils.checkpoint as ckpt_mod

from invariant_kernel.kernels.common.checkpoint_frame import (
    active_checkpoint_frame,
    detect_checkpoint_phase,
)
from invariant_kernel.kernels.common.dist_p2p import (
    canonical_tree_reduce_kernel,
    load_and_reduce_tree,
    p2p_tree_reduce_kernel,
)
from invariant_kernel.kernels.common.ep_tree import (
    bf16_row_parallel_tree_forward,
    ensure_bf16_aligned16,
    fp8_row_parallel_tree_forward,
)
from invariant_kernel.kernels.common.fp8.mxfp8 import (
    dequantize_fp8_2d_blockwise_to_bf16,
    dequantize_mxfp4_1x32_to_bf16,
)
from invariant_kernel.kernels.common.linear.fp32_splitk import (
    decompose_fp32_to_bf16x3_kernel,
    fp32_serial_linear_kernel,
    fp32_splitk_fold_splits_kernel,
    fp32_splitk_k_chunk,
    fp32_splitk_linear_kernel,
)
from invariant_kernel.kernels.common.moe.ep_all2all import _detect_checkpoint_fc1_mode
from invariant_kernel.kernels.deepseek_v41 import ep_tree as dsv41_ep_tree
from invariant_kernel.kernels.deepseek_v41.router_rope import dsv41_active_checkpoint_frame
from invariant_kernel.kernels.glm5 import ep_tree as glm5_ep_tree
from invariant_kernel.kernels.glm5.sparse_mla import _detect_checkpoint_recompute_mode


def _independent_ue8m0_to_fp32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Bit-level UE8M0 -> FP32 oracle independent of ``mxfp8.ue8m0_to_fp32``."""
    raw = scale_u8.to(torch.int32)
    out = torch.empty(scale_u8.shape, dtype=torch.float32, device=scale_u8.device)
    flat_in = raw.reshape(-1).tolist()
    flat_out = []
    for byte in flat_in:
        if byte == 255:
            flat_out.append(float("nan"))
        else:
            flat_out.append(2.0 ** (byte - 127))
    out.reshape(-1).copy_(torch.tensor(flat_out, dtype=torch.float32))
    return out


def _independent_decode_e2m1_nibble(nib: int) -> float:
    """IEEE/OCP FP4 E2M1 bit-field decoder independent of lookup tables."""
    sign = -1.0 if (nib & 0x8) else 1.0
    exp = (nib >> 1) & 0x3
    mant = nib & 0x1
    if exp == 0:
        val = 0.5 * mant
    else:
        val = (1.0 + 0.5 * mant) * (2.0 ** (exp - 1))
    return sign * val


def test_checkpoint_frame_outside_and_non_reentrant_pass1_pass2() -> None:
    """Shared detector tracks outside / Pass-1 / Pass-2 with identical frame identity."""
    assert active_checkpoint_frame() == (0, None)
    assert detect_checkpoint_phase() == 0
    assert detect_checkpoint_phase(include_reentrant_graph_task=False) == 0
    assert _detect_checkpoint_fc1_mode() == 0
    assert _detect_checkpoint_recompute_mode() == 0
    assert dsv41_active_checkpoint_frame() == (0, None)

    events: list[tuple[int, Any, int, int, int, tuple[int, Any]]] = []

    def _body(x: torch.Tensor) -> torch.Tensor:
        mode, frame = active_checkpoint_frame()
        events.append(
            (
                mode,
                frame,
                detect_checkpoint_phase(),
                _detect_checkpoint_fc1_mode(),
                _detect_checkpoint_recompute_mode(),
                dsv41_active_checkpoint_frame(),
            )
        )
        return (x * x).sin()

    inp = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    out = ckpt_mod.checkpoint(_body, inp, use_reentrant=False)
    out.sum().backward()

    assert len(events) == 2
    p1_mode, p1_frame, p1_phase, p1_fc1, p1_mla, p1_dsv41 = events[0]
    p2_mode, p2_frame, p2_phase, p2_fc1, p2_mla, p2_dsv41 = events[1]

    assert (p1_mode, p1_phase, p1_fc1, p1_mla) == (1, 1, 1, 1)
    assert (p2_mode, p2_phase, p2_fc1, p2_mla) == (2, 2, 2, 2)
    assert p1_frame is not None
    assert p2_frame is p1_frame
    assert p1_dsv41 == (1, p1_frame)
    assert p2_dsv41 == (2, p2_frame)


@pytest.mark.parametrize(
    ("shape", "block_size"),
    [
        ((64, 64), (32, 32)),
        ((16, 64), (1, 32)),
        ((128, 256), (128, 128)),
        ((32, 64), None),
    ],
)
def test_dequantize_fp8_2d_blockwise_to_bf16_matches_independent_oracle(
    shape: tuple[int, int],
    block_size: tuple[int, int] | None,
) -> None:
    """2D blockwise FP8 dequantization is 0-ULP vs independent pure-PyTorch oracle."""
    n, k = shape
    bo, bi = (32, 32) if block_size is None else block_size
    gen = torch.Generator().manual_seed(100 + n + k)
    w_fp8 = (torch.randn(n, k, generator=gen) * 3.0).to(torch.float8_e4m3fn)
    scale_u8 = torch.randint(120, 134, (n // bo, k // bi), generator=gen, dtype=torch.uint8)

    got_u8 = dequantize_fp8_2d_blockwise_to_bf16(w_fp8, scale_u8, block_size=block_size)
    s_ref = _independent_ue8m0_to_fp32(scale_u8)
    s_expanded = s_ref.repeat_interleave(bo, dim=0).repeat_interleave(bi, dim=1)
    ref_bf16 = (w_fp8.to(torch.float32) * s_expanded).to(torch.bfloat16)
    assert torch.equal(got_u8.view(torch.uint16), ref_bf16.view(torch.uint16))

    # Non-contiguous FP32 scale path must work identically without .view() errors.
    scale_f32_nc = torch.randn(n // bo, (k // bi) * 2, generator=gen, dtype=torch.float32)[:, ::2]
    assert not scale_f32_nc.is_contiguous()
    got_f32 = dequantize_fp8_2d_blockwise_to_bf16(w_fp8, scale_f32_nc, block_size=block_size)
    s_nc_exp = scale_f32_nc.repeat_interleave(bo, dim=0).repeat_interleave(bi, dim=1)
    ref_nc = (w_fp8.to(torch.float32) * s_nc_exp).to(torch.bfloat16)
    assert torch.equal(got_f32.view(torch.uint16), ref_nc.view(torch.uint16))

    # Scalar scale & meta tensor paths.
    scalar_s = torch.tensor([0.25], dtype=torch.float32)
    got_scalar = dequantize_fp8_2d_blockwise_to_bf16(w_fp8, scalar_s)
    ref_scalar = (w_fp8.to(torch.float32) * 0.25).to(torch.bfloat16)
    assert torch.equal(got_scalar.view(torch.uint16), ref_scalar.view(torch.uint16))

    meta_out = dequantize_fp8_2d_blockwise_to_bf16(
        torch.empty(shape, dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((n // bo, k // bi), dtype=torch.uint8, device="meta"),
        block_size=block_size,
    )
    assert meta_out.is_meta and meta_out.shape == shape and meta_out.dtype is torch.bfloat16


def test_dequantize_fp8_2d_blockwise_fail_fast_validation() -> None:
    """Invalid shapes and non-divisible block sizes fail fast with ValueError."""
    w = torch.zeros((32, 64), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="2D weight"):
        dequantize_fp8_2d_blockwise_to_bf16(w.unsqueeze(0), torch.ones((1, 2), dtype=torch.uint8))
    with pytest.raises(ValueError, match="scale shape"):
        dequantize_fp8_2d_blockwise_to_bf16(w, torch.ones((2, 2), dtype=torch.uint8), block_size=(32, 32))
    with pytest.raises(ValueError, match="divisible"):
        dequantize_fp8_2d_blockwise_to_bf16(w, torch.ones((1, 1), dtype=torch.uint8), block_size=(30, 32))


@pytest.mark.parametrize("packed_dtype", [torch.uint8, torch.int8])
@pytest.mark.parametrize("prefix", [(4,), (2, 3)])
def test_dequantize_mxfp4_1x32_to_bf16_matches_independent_e2m1_oracle(
    packed_dtype: torch.dtype,
    prefix: tuple[int, ...],
) -> None:
    """MXFP4 1x32 dequantization matches bit-level E2M1 oracle across int8/uint8 & inference_mode."""
    k_full = 64
    gen = torch.Generator().manual_seed(2026 + len(prefix) + (1 if packed_dtype is torch.int8 else 0))
    raw_u8 = torch.randint(0, 256, (*prefix, k_full // 2), generator=gen, dtype=torch.uint8)
    packed = raw_u8.view(torch.int8) if packed_dtype is torch.int8 else raw_u8
    scale_u8 = torch.randint(122, 132, (*prefix, k_full // 32), generator=gen, dtype=torch.uint8)

    # First call under torch.inference_mode(True) verifies the cached LUT never leaks
    # inference-mode status onto subsequent normal autograd calls.
    with torch.inference_mode(True):
        got_inf = dequantize_mxfp4_1x32_to_bf16(packed, scale_u8)
    got = dequantize_mxfp4_1x32_to_bf16(packed, scale_u8)
    assert torch.equal(got.view(torch.uint16), got_inf.view(torch.uint16))

    # Build completely independent bit-level E2M1 + UE8M0 reference.
    decoded = torch.empty((*prefix, k_full), dtype=torch.float32)
    flat_u8 = raw_u8.reshape(-1, k_full // 2).tolist()
    flat_dec = decoded.reshape(-1, k_full)
    for row_i, row_bytes in enumerate(flat_u8):
        vals = []
        for b in row_bytes:
            vals.append(_independent_decode_e2m1_nibble(b & 0x0F))
            vals.append(_independent_decode_e2m1_nibble((b >> 4) & 0x0F))
        flat_dec[row_i] = torch.tensor(vals, dtype=torch.float32)
    s_ref = _independent_ue8m0_to_fp32(scale_u8).repeat_interleave(32, dim=-1)
    ref_bf16 = (decoded * s_ref).to(torch.bfloat16)
    assert torch.equal(got.view(torch.uint16), ref_bf16.view(torch.uint16))

    # Floating-point scale path + meta path.
    scale_f32 = torch.randn((*prefix, k_full // 32), generator=gen, dtype=torch.float32)
    got_f32 = dequantize_mxfp4_1x32_to_bf16(packed, scale_f32)
    ref_f32 = (decoded * scale_f32.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
    assert torch.equal(got_f32.view(torch.uint16), ref_f32.view(torch.uint16))

    meta_out = dequantize_mxfp4_1x32_to_bf16(
        torch.empty((*prefix, k_full // 2), dtype=packed_dtype, device="meta"),
        torch.empty((*prefix, k_full // 32), dtype=torch.uint8, device="meta"),
    )
    assert meta_out.is_meta and meta_out.shape == (*prefix, k_full) and meta_out.dtype is torch.bfloat16


def test_dequantize_mxfp4_fail_fast_validation() -> None:
    """Invalid dtype, block size, or scale shape fail fast with ValueError."""
    w = torch.zeros((4, 16), dtype=torch.uint8)
    s = torch.ones((4, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="int8 or uint8"):
        dequantize_mxfp4_1x32_to_bf16(w.to(torch.int16), s)
    with pytest.raises(ValueError, match="positive even"):
        dequantize_mxfp4_1x32_to_bf16(w, s, block_size=31)
    with pytest.raises(ValueError, match="scale shape"):
        dequantize_mxfp4_1x32_to_bf16(w, torch.ones((4, 2), dtype=torch.uint8))


def test_common_ep_tree_wrappers_cpu_binary_tree_and_sm100_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both dsv41 and glm5 ep_tree wrappers share the common core & canonical fast-path routing."""
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(4, 64, generator=gen, dtype=torch.bfloat16)
    w = torch.randn(16, 64, generator=gen, dtype=torch.bfloat16)

    def _cpu_linear(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a.to(torch.float32), b.to(torch.float32).t()).to(torch.bfloat16)

    # Independent binary tree reduce oracle for tp_tree_leaves=4: ((p0 + p1) + (p2 + p3)).
    partials = [_cpu_linear(x[:, i * 16 : (i + 1) * 16], w[:, i * 16 : (i + 1) * 16]) for i in range(4)]
    expected = (partials[0] + partials[1]) + (partials[2] + partials[3])

    out_common = bf16_row_parallel_tree_forward(x, w, tp_tree_leaves=4, bf16_linear_fn=_cpu_linear)
    out_dsv41 = dsv41_ep_tree.dsv41_bf16_row_parallel_tree_forward(
        x, w, tp_tree_leaves=4, bf16_linear_fn=_cpu_linear
    )
    out_glm5 = glm5_ep_tree.glm5_bf16_row_parallel_tree_forward(
        x, w, tp_tree_leaves=4, bf16_linear_fn=_cpu_linear
    )
    assert torch.equal(out_common.view(torch.uint16), expected.view(torch.uint16))
    assert torch.equal(out_dsv41.view(torch.uint16), expected.view(torch.uint16))
    assert torch.equal(out_glm5.view(torch.uint16), expected.view(torch.uint16))

    # GLM-5 canonical linear fast-path routing spy via common core.
    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)
        dtype = torch.bfloat16

        def __init__(self, shape: tuple[int, int]) -> None:
            self.shape = shape

    called: list[tuple[int, int]] = []

    def _spy_tp_local(a: Any, b: Any, *, num_leaves: int, tp_size: int) -> torch.Tensor:
        called.append((num_leaves, tp_size))
        return torch.zeros((4, 16), dtype=torch.bfloat16)

    def _canonical_glm5(a: Any, b: Any) -> torch.Tensor:
        raise AssertionError("slow slice fallback must not run for canonical linear")

    _canonical_glm5._is_canonical_glm5_bf16_linear = True  # type: ignore[attr-defined]

    monkeypatch.setattr(glm5_ep_tree, "is_sm100", lambda dev: True)
    monkeypatch.setattr(glm5_ep_tree, "_ensure_bf16_aligned16", lambda t: t)
    monkeypatch.setattr(glm5_ep_tree, "tp_row_parallel_linear_local_forward", _spy_tp_local)
    glm5_ep_tree.glm5_bf16_row_parallel_tree_forward(
        _FakeCudaTensor((4, 64)),  # type: ignore[arg-type]
        _FakeCudaTensor((16, 64)),  # type: ignore[arg-type]
        tp_tree_leaves=4,
        bf16_linear_fn=_canonical_glm5,
    )
    assert called == [(4, 1)]

    # Sanity-check public helper exports.
    assert ensure_bf16_aligned16(x).dtype is torch.bfloat16
    assert callable(fp8_row_parallel_tree_forward)


def test_common_fp32_splitk_and_dist_p2p_exports_and_dedup_hygiene() -> None:
    """Shared split-K and P2P tree kernels are public, outer-dim-only, and deduplicated."""
    assert callable(fp32_splitk_k_chunk)
    assert list(fp32_splitk_linear_kernel.do_not_specialize) == ["M"]
    assert list(fp32_splitk_fold_splits_kernel.do_not_specialize) == ["M"]
    assert list(fp32_serial_linear_kernel.do_not_specialize) == ["M"]
    assert list(decompose_fp32_to_bf16x3_kernel.do_not_specialize) == ["n_elem"]

    assert callable(load_and_reduce_tree)
    assert "ROUND_BF16" in canonical_tree_reduce_kernel.arg_names
    assert "ROUND_BF16" in p2p_tree_reduce_kernel.arg_names
    assert list(canonical_tree_reduce_kernel.do_not_specialize) == ["elem_count"]
    assert list(p2p_tree_reduce_kernel.do_not_specialize) == ["elem_count"]

    # Confirm cloned private kernels were deleted from model modules.
    repo_root = Path(__file__).resolve().parents[2]
    kernels_root = repo_root / "src" / "invariant_kernel" / "kernels"
    forbidden_defs = {
        "deepseek_v41/compressor.py": {
            "_dsv41_comp_k_chunk",
            "_dsv41_comp_splitk_kernel",
            "_dsv41_comp_fold_splits_kernel",
            "_dsv41_comp_serial_kernel",
            "_dsv41_comp_decompose_fp32_to_bf16x3_kernel",
        },
        "deepseek_v41/router_rope.py": {
            "_dsv41_router_k_chunk",
            "_dsv41_router_logits_splitk_kernel",
            "_dsv41_router_logits_fold_splits_kernel",
            "_dsv41_router_logits_serial_kernel",
            "_dsv41_decompose_fp32_to_bf16x3_kernel",
        },
        "glm5/router_rope.py": {
            "_glm5_router_k_chunk",
            "_glm5_router_logits_splitk_kernel",
            "_glm5_router_logits_fold_splits_kernel",
            "_glm5_router_logits_serial_kernel",
            "_glm5_decompose_fp32_to_bf16x3_kernel",
        },
        "deepseek_v41/indexer.py": {
            "_load_and_reduce_fp32_tree",
            "_dsv41_canonical_fp32_tree_reduce_kernel",
            "_dsv41_p2p_fp32_tree_reduce_kernel",
        },
    }
    for rel, banned in forbidden_defs.items():
        tree = ast.parse((kernels_root / rel).read_text(encoding="utf-8"))
        defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        overlap = defined & banned
        assert not overlap, f"Cloned kernels still defined in {rel}: {sorted(overlap)}"


@pytest.mark.parametrize(
    ("round_bf16", "ptr_ty", "num_leaves"),
    [
        (True, "*bf16", 1),
        (True, "*bf16", 2),
        (True, "*bf16", 8),
        (False, "*fp32", 1),
        (False, "*fp32", 4),
        (False, "*fp32", 8),
    ],
)
def test_dist_p2p_canonical_tree_reduce_compiles_sm100_offline(
    round_bf16: bool,
    ptr_ty: str,
    num_leaves: int,
) -> None:
    """Offline SM100 Triton PTX compile proof for both BF16 and FP32 canonical tree reduce."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    src = ASTSource(
        fn=canonical_tree_reduce_kernel,
        signature={
            "leaves_ptr": ptr_ty,
            "out_ptr": ptr_ty,
            "elem_count": "i32",
            "stride_plane": "i32",
        },
        constexprs={"NUM_LEAVES": num_leaves, "BLOCK": 1024, "ROUND_BF16": round_bf16},
    )
    compiled = triton_compile(
        src,
        target=GPUTarget("cuda", 100, 32),
        options={"num_warps": 8, "num_stages": 1},
    )
    assert compiled.asm.get("ptx")


@pytest.mark.parametrize("gemm_mode", [0, 1, 2])
def test_fp32_splitk_and_bf16x3_kernels_compile_sm100_offline(gemm_mode: int) -> None:
    """Offline SM100 Triton PTX compile proof for unified split-K/serial/fold/bf16x3 kernels."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    a_ty = "*fp32" if gemm_mode == 2 else "*bf16"
    b_ty = "*bf16" if gemm_mode == 0 else "*fp32"
    target = GPUTarget("cuda", 100, 32)
    opts = {"num_warps": 4, "num_stages": 2}

    splitk_src = ASTSource(
        fn=fp32_splitk_linear_kernel,
        signature={
            "a_ptr": a_ty,
            "b_ptr": b_ty,
            "partial_ptr": "*fp32",
            "M": "i32",
            "stride_am": "i32",
            "stride_ak": "i32",
            "stride_bn": "i32",
            "stride_bk": "i32",
        },
        constexprs={
            "N": 256,
            "K": 5120,
            "BM": 16,
            "BN": 64,
            "BK": 64,
            "CHUNK_K": 640,
            "GEMM_MODE": gemm_mode,
        },
    )
    assert triton_compile(splitk_src, target=target, options=opts).asm.get("ptx")

    serial_src = ASTSource(
        fn=fp32_serial_linear_kernel,
        signature={
            "a_ptr": a_ty,
            "b_ptr": b_ty,
            "out_ptr": "*fp32",
            "M": "i32",
            "stride_am": "i32",
            "stride_ak": "i32",
            "stride_bn": "i32",
            "stride_bk": "i32",
        },
        constexprs={
            "N": 256,
            "K": 5120,
            "BM": 16,
            "BN": 64,
            "BK": 64,
            "CHUNK_K": 640,
            "NUM_SPLITS": 8,
            "GEMM_MODE": gemm_mode,
        },
    )
    assert triton_compile(serial_src, target=target, options=opts).asm.get("ptx")

    if gemm_mode == 0:
        fold_src = ASTSource(
            fn=fp32_splitk_fold_splits_kernel,
            signature={"partial_ptr": "*fp32", "out_ptr": "*bf16", "M": "i32"},
            constexprs={"N": 256, "NUM_SPLITS": 8, "BLOCK_ELEMS": 1024},
        )
        assert triton_compile(fold_src, target=target, options={"num_warps": 4, "num_stages": 1}).asm.get("ptx")

        dec_src = ASTSource(
            fn=decompose_fp32_to_bf16x3_kernel,
            signature={
                "w_ptr": "*fp32",
                "w0_ptr": "*bf16",
                "w1_ptr": "*bf16",
                "w2_ptr": "*bf16",
                "n_elem": "i32",
            },
            constexprs={"BLOCK": 1024},
        )
        assert triton_compile(dec_src, target=target, options={"num_warps": 4, "num_stages": 1}).asm.get("ptx")


@pytest.mark.parametrize(
    ("is_paged", "is_dual", "paged_mode"),
    [
        (False, False, 0),
        (True, False, 2),
        (True, True, 2),
    ],
)
def test_sparse_mqa_guarded_triton_kernels_compile_sm100_offline(
    is_paged: bool,
    is_dual: bool,
    paged_mode: int,
) -> None:
    """Offline SM100 Triton PTX compile proof for device-assert-guarded sparse_mqa kernels."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    from invariant_kernel.kernels.deepseek_v41 import sparse_mqa

    target = GPUTarget("cuda", 100, 32)
    if not is_paged:
        topk_src = ASTSource(
            fn=sparse_mqa._resolve_global_topk_kernel,
            signature={
                "topk_ptr": "*i32",
                "doc_k_start_ptr": "*i32",
                "doc_k_len_ptr": "*i32",
                "out_ptr": "*i32",
                "t_q": "i32",
                "t_kv": "i32",
                "k_top": "i32",
                "batch_s_q": "i32",
                "batch_s_kv": "i32",
                "stride_tk_t": "i32",
                "stride_tk_k": "i32",
            },
            constexprs={"HAS_VARLEN": True, "BLOCK_K": 128},
        )
        assert triton_compile(topk_src, target=target, options={"num_warps": 4, "num_stages": 1}).asm.get("ptx")

    virt_src = ASTSource(
        fn=sparse_mqa._dsv41_sparse_mqa_triton_virtual_kernel,
        signature={
            "q_ptr": "*bf16",
            "kv_ptr": "*bf16",
            "attn_sink_ptr": "*fp32",
            "topk_ptr": "*i32",
            "doc_k_start_ptr": "*i32",
            "doc_k_len_ptr": "*i32",
            "block_table_ptr": "*i32",
            "seq_lens_ptr": "*i32",
            "req_id_ptr": "*i32",
            "win_kv_ptr": "*bf16",
            "win_block_table_ptr": "*i32",
            "win_seq_lens_ptr": "*i32",
            "out_ptr": "*bf16",
            "lse_ptr": "*fp32",
            "t_q": "i32",
            "t_kv": "i32",
            "t_win_kv": "i32",
            "k_top": "i32",
            "num_regions": "i32",
            "block_size": "i32",
            "max_blocks": "i32",
            "win_block_size": "i32",
            "win_max_blocks": "i32",
            "win_k_slots": "i32",
            "win_idx_offset": "i32",
            "batch_s_q": "i32",
            "batch_s_kv": "i32",
            "scale_log2": "fp32",
            "stride_q_t": "i32",
            "stride_q_h": "i32",
            "stride_q_d": "i32",
            "stride_kv_t": "i32",
            "stride_kv_d": "i32",
            "stride_c_blk": "i32",
            "stride_c_tok": "i32",
            "stride_c_d": "i32",
            "stride_w_blk": "i32",
            "stride_w_tok": "i32",
            "stride_w_d": "i32",
            "stride_tk_t": "i32",
            "stride_tk_k": "i32",
            "stride_bt_b": "i32",
            "stride_bt_k": "i32",
            "stride_wbt_b": "i32",
            "stride_wbt_k": "i32",
            "stride_o_t": "i32",
            "stride_o_h": "i32",
            "stride_o_d": "i32",
            "stride_lse_t": "i32",
            "stride_lse_h": "i32",
        },
        constexprs={
            "H_Q": 32,
            "BLOCK_H": 32,
            "IS_PAGED": is_paged,
            "IS_DUAL": is_dual,
            "HAS_VARLEN": not is_paged,
            "PAGED_MODE": paged_mode,
            "RETURN_LSE": False,
        },
    )
    assert triton_compile(virt_src, target=target, options={"num_warps": 4, "num_stages": 1}).asm.get("ptx")


