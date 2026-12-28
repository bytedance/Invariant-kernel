# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract and SM100 GPU 0-ULP parity tests for GLM-5 TP-tree and EP-tree kernels."""

from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward
from invariant_kernel.kernels.common.fp8.quant import (
    FP8_BLOCK_SIZE,
    fp8_quantize_weight_128x128,
)
from invariant_kernel.kernels.common.linear.tp_tree import (
    SUPPORTED_NUM_LEAVES,
    resolve_tp_tree_geometry,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu import (
    SUPPORTED_EP_TREE_LEAVES,
    sm100_swiglu_moe_combine_slots,
)
from invariant_kernel.kernels.glm5.ep_tree import (
    SUPPORTED_GLM5_EP_TREE_LEAVES,
    SUPPORTED_GLM5_TREE_LEAVES,
    glm5_bf16_row_parallel_tree_forward,
    glm5_canonical_bf16_tree_reduce,
    glm5_combine_k8_ep_tree,
    glm5_fp8_row_parallel_tree_forward,
)


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    if not is_sm100(dev):
        pytest.skip("SM100 CUDA required")
    return dev


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum().item())


def _ref_fp8_row_parallel_tree(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    tp_tree_leaves: int,
) -> torch.Tensor:
    k = int(x_2d.shape[-1])
    k_leaf = k // tp_tree_leaves
    x_bf16 = x_2d if x_2d.dtype is torch.bfloat16 else x_2d.to(torch.bfloat16)
    partials = []
    for r in range(tp_tree_leaves):
        s, e = r * k_leaf, (r + 1) * k_leaf
        wq_r, ws_r = fp8_quantize_weight_128x128(
            weight[:, s:e].contiguous(),
            use_ue8m0=True,
            round_bf16=True,
            transform_for_deepgemm=True,
        )
        partials.append(sm100_fp8_linear_forward(x_bf16[:, s:e].contiguous(), wq_r, ws_r, use_ue8m0=True))
    return glm5_canonical_bf16_tree_reduce(partials)


def _ref_k8_ep_tree_combine(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    ep_tree_leaves: int,
) -> torch.Tensor:
    m = int(topk_ids.shape[0])
    h = int(y_rows.shape[-1])
    e_per_leaf = num_experts // ep_tree_leaves
    y_f32 = y_rows.reshape(-1, h).to(torch.float32)
    ids = topk_ids.to(torch.int64)
    wts = topk_weights.to(torch.float32)
    leaves_out = []
    for leaf in range(ep_tree_leaves):
        p = []
        for s in range(8):
            eid = ids[:, s]
            valid = (eid >= 0) & (eid < num_experts) & ((eid // e_per_leaf) == leaf)
            if inv_perm is not None:
                row_idx = inv_perm[:, s].to(torch.int64)
                valid = valid & (row_idx >= 0)
                safe_idx = torch.where(valid, row_idx, torch.zeros_like(row_idx))
            else:
                safe_idx = torch.arange(m, device=y_rows.device, dtype=torch.int64) * 8 + s
            xs = torch.where(valid[:, None], y_f32[safe_idx], torch.zeros((m, h), device=y_rows.device))
            ws = torch.where(valid, wts[:, s], torch.zeros_like(wts[:, s]))
            p.append(xs * ws[:, None])
        t = p[0] + p[4]
        t = t + (p[1] + p[5])
        t = t + (p[2] + p[6])
        t = t + (p[3] + p[7])
        t = torch.where(t == 0.0, torch.zeros_like(t), t)
        leaves_out.append(t.to(torch.bfloat16))
    return glm5_canonical_bf16_tree_reduce(leaves_out)


def test_glm5_ep_tree_cpu_contracts() -> None:
    """CPU contract: shared tp_tree and sm100_swiglu support 2/4/8 leaves for GLM-5."""
    assert SUPPORTED_NUM_LEAVES == (2, 4, 8)
    assert SUPPORTED_EP_TREE_LEAVES == (0, 2, 4, 8)
    assert SUPPORTED_GLM5_EP_TREE_LEAVES == (0, 2, 4, 8)
    assert SUPPORTED_GLM5_TREE_LEAVES == (1, 2, 4, 8)

    assert resolve_tp_tree_geometry(2048, num_leaves=2, tp_size=1) == (1, 2, 1024)
    assert resolve_tp_tree_geometry(1024, num_leaves=2, tp_size=2) == (2, 1, 1024)

    # CPU canonical BF16 tree reduce and custom bf16_linear_fn fallback
    x = torch.randn((4, 32), dtype=torch.bfloat16)
    w = torch.randn((16, 32), dtype=torch.bfloat16)
    for leaves in (1, 2, 4, 8):
        out = glm5_bf16_row_parallel_tree_forward(
            x,
            w,
            tp_tree_leaves=leaves,
            bf16_linear_fn=lambda a, b: torch.nn.functional.linear(a, b),
        )
        assert out.shape == (4, 16) and out.dtype is torch.bfloat16

    with pytest.raises(ValueError, match="tp_tree_leaves"):
        glm5_fp8_row_parallel_tree_forward(x, w, tp_tree_leaves=3)
    with pytest.raises(ValueError, match="use_ue8m0"):
        glm5_fp8_row_parallel_tree_forward(x, w, tp_tree_leaves=2, use_ue8m0=False)
    with pytest.raises(ValueError, match="ep_tree_leaves"):
        glm5_combine_k8_ep_tree(
            torch.zeros((4, 8, 16), dtype=torch.bfloat16),
            None,
            torch.zeros((4, 8), dtype=torch.int32),
            torch.ones((4, 8), dtype=torch.float32),
            num_experts=16,
            ep_tree_leaves=3,
        )


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize(
    "n,k",
    [
        (6144, 16384),  # GLM-5.3 o_proj
        (6144, 12288),  # GLM-5.3 dense mlp.down_proj
        (6144, 2048),   # GLM-5.3 shared_experts.down_proj
    ],
)
@pytest.mark.parametrize("tp_leaves", [2, 4, 8])
@pytest.mark.parametrize("m", [17, 513])
def test_glm5_fp8_row_parallel_tree_0ulp_parity(n: int, k: int, tp_leaves: int, m: int) -> None:
    """Fused zero-partial tp_tree_cute matches 8-partial DeepGEMM+tree reference at 0-ULP."""
    dev = _require_sm100()
    gen = torch.Generator(device="cpu").manual_seed(5000 + n + k + tp_leaves * 31 + m)
    x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(dev)
    w_bf16 = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(dev)

    ref = _ref_fp8_row_parallel_tree(x, w_bf16, tp_leaves)
    got = glm5_fp8_row_parallel_tree_forward(x, w_bf16, tp_tree_leaves=tp_leaves, use_ue8m0=True)
    assert _diff_bits(got, ref) == 0, (
        f"FP8 tp_tree 0-ULP mismatch for N={n}, K={k}, leaves={tp_leaves}, M={m}"
    )

    if k == 2048 and m == 17:
        # Also verify FP32 weight master path matches round_bf16=True reference at 0-ULP.
        w_fp32 = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.02).to(dev)
        ref_f32 = _ref_fp8_row_parallel_tree(x, w_fp32, tp_leaves)
        got_f32 = glm5_fp8_row_parallel_tree_forward(x, w_fp32, tp_tree_leaves=tp_leaves, use_ue8m0=True)
        assert _diff_bits(got_f32, ref_f32) == 0, f"FP32-weight FP8 tp_tree mismatch for leaves={tp_leaves}"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("tp_leaves", [2, 4, 8])
@pytest.mark.parametrize("m", [17, 513])
def test_glm5_bf16_row_parallel_tree_0ulp_parity(tp_leaves: int, m: int) -> None:
    """Shared tp_tree BF16 delegation matches per-leaf deep_gemm.bf16_gemm_nt at 0-ULP."""
    dev = _require_sm100()
    from invariant_kernel.integrations.transformers.glm5.modeling import glm5_bf16_linear_forward

    n, k = 6144, 2048
    k_leaf = k // tp_leaves
    gen = torch.Generator(device="cpu").manual_seed(6100 + tp_leaves * 17 + m)
    x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(dev)
    w = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(dev)

    partials = [
        glm5_bf16_linear_forward(x[:, r * k_leaf : (r + 1) * k_leaf].contiguous(), w[:, r * k_leaf : (r + 1) * k_leaf].contiguous())
        for r in range(tp_leaves)
    ]
    ref = glm5_canonical_bf16_tree_reduce(partials)
    got = glm5_bf16_row_parallel_tree_forward(
        x, w, tp_tree_leaves=tp_leaves, bf16_linear_fn=glm5_bf16_linear_forward
    )
    assert _diff_bits(got, ref) == 0, f"BF16 tp_tree mismatch for leaves={tp_leaves}, M={m}"


@pytest.mark.gpu
@pytest.mark.kernel
@pytest.mark.gate1
@pytest.mark.parametrize("ep_leaves", [2, 4, 8])
@pytest.mark.parametrize("use_inv_perm", [False, True])
def test_glm5_combine_k8_ep_tree_0ulp_parity(ep_leaves: int, use_inv_perm: bool) -> None:
    """Shared sm100_swiglu top_k=8 ep_tree combine matches reference at exact 0-ULP."""
    dev = _require_sm100()
    m, hidden, num_experts = 65, 6144, 256
    gen = torch.Generator(device="cpu").manual_seed(7200 + ep_leaves * 13 + int(use_inv_perm))
    y_rows = (torch.randn((m * 8, hidden), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(dev)
    # Inject exact -0.0 cases on row 0
    y_rows[:8].zero_()
    ids = torch.randint(0, num_experts, (m, 8), generator=gen, dtype=torch.int32).to(dev)
    # Inject out-of-range expert ID on one slot
    ids[1, 3] = -1
    wts = (torch.randn((m, 8), generator=gen, dtype=torch.float32) * 0.5).to(dev)
    wts[0] = -1.0  # produces -0.0 * 0.0 -> must canonicalize to +0.0

    if use_inv_perm:
        perm = torch.randperm(m * 8, generator=gen, dtype=torch.int32).view(m, 8).to(dev)
        perm[2, 5] = -1  # invalid inv_perm slot must be safely masked
        inv_perm = perm
    else:
        inv_perm = None

    ref = _ref_k8_ep_tree_combine(
        y_rows, inv_perm, ids, wts, num_experts=num_experts, ep_tree_leaves=ep_leaves
    )
    got = glm5_combine_k8_ep_tree(
        y_rows, inv_perm, ids, wts, num_experts=num_experts, ep_tree_leaves=ep_leaves
    )
    assert _diff_bits(got, ref) == 0, f"k8 ep_tree mismatch for leaves={ep_leaves}, inv={use_inv_perm}"
    # Verify direct sm100_swiglu_moe_combine_slots entry produces bit-identical output
    got_direct = sm100_swiglu_moe_combine_slots(
        y_rows if use_inv_perm else y_rows.view(m, 8, hidden),
        wts,
        ids,
        num_experts,
        inverse=inv_perm,
        ep_tree_leaves=ep_leaves,
    )
    assert _diff_bits(got_direct, ref) == 0


def test_canonical_bf16_tree_reduce_delegates_output_kwarg_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU unit test: ep_tree.canonical_bf16_tree_reduce forwards ``output=out`` (never ``out=``)."""
    import inspect

    from invariant_kernel.kernels.common import dist_p2p
    from invariant_kernel.kernels.common.moe import ep_tree

    # Guard against signature drift between ep_tree and dist_p2p.
    dist_sig = inspect.signature(dist_p2p.canonical_bf16_tree_reduce)
    assert "output" in dist_sig.parameters
    assert "out" not in dist_sig.parameters

    calls: list[tuple[tuple[int, ...], torch.Tensor | None]] = []

    def _strict_dist_reduce(
        leaves: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        calls.append((tuple(leaves.shape), output))
        res = leaves[0] + leaves[1] if leaves.shape[0] == 2 else leaves[0]
        if output is not None:
            output.copy_(res)
            return output
        return res

    monkeypatch.setattr(ep_tree, "_dist_canonical_bf16_tree_reduce", _strict_dist_reduce)

    # 1. Stacked 3D Tensor branch -> must delegate with ``output=out``.
    stacked = torch.randn((2, 4, 8), dtype=torch.bfloat16)
    out_buf = torch.empty((4, 8), dtype=torch.bfloat16)
    got = ep_tree.canonical_bf16_tree_reduce(stacked, out=out_buf)
    assert got is out_buf
    assert len(calls) == 1
    assert calls[0] == ((2, 4, 8), out_buf)
    assert _diff_bits(got, stacked[0] + stacked[1]) == 0

    # 2. Sequence-of-CUDA-BF16-2D branch -> simulate CUDA check and verify ``output=out``.
    class _FakeCudaLeaf:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 2

        def __init__(self, tensor: torch.Tensor) -> None:
            self._t = tensor

    leaf0 = torch.randn((4, 8), dtype=torch.bfloat16)
    leaf1 = torch.randn((4, 8), dtype=torch.bfloat16)
    orig_stack = torch.stack

    def _stack_unwrap(tensors, dim=0):
        return orig_stack([t._t if isinstance(t, _FakeCudaLeaf) else t for t in tensors], dim=dim)

    monkeypatch.setattr(torch, "stack", _stack_unwrap)
    out_buf2 = torch.empty((4, 8), dtype=torch.bfloat16)
    got2 = ep_tree.canonical_bf16_tree_reduce(
        [_FakeCudaLeaf(leaf0), _FakeCudaLeaf(leaf1)],  # type: ignore[list-item]
        out=out_buf2,
    )
    assert got2 is out_buf2
    assert len(calls) == 2
    assert calls[1] == ((2, 4, 8), out_buf2)
    assert _diff_bits(got2, leaf0 + leaf1) == 0

    # 3. Pure-CPU 4-leaf sequence with ``out=`` writes exact binary-tree reduction into ``out``.
    leaves_cpu = [torch.randn((3, 5), dtype=torch.bfloat16) for _ in range(4)]
    out_cpu = torch.empty((3, 5), dtype=torch.bfloat16)
    got_cpu = ep_tree.canonical_bf16_tree_reduce(leaves_cpu, out=out_cpu)
    assert got_cpu is out_cpu
    expected_cpu = (leaves_cpu[0] + leaves_cpu[1]) + (leaves_cpu[2] + leaves_cpu[3])
    assert _diff_bits(got_cpu, expected_cpu) == 0
