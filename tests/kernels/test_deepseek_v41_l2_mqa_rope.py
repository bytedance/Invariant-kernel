# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Lever 2B (L2-2 Grouped ``wo_a`` FP8 Backward & L2-4 In-Place Trailing RoPE) 0-ULP tests.

Covers:
- L2-2: Single-launch SM100 grouped FP8 ``wo_a`` backward (``m_grouped_fp8_gemm_nt_contiguous``
  for ``dx`` + strided CuTe col-quant + ``k_grouped_fp8_gemm_tn_contiguous`` for ``dw``)
  across ``G in {1, 8}``, ``T in {16, 129, 513}``, all ``(need_dx, need_dw)`` combinations,
  non-contiguous ``dy``, small-magnitude (``1e-6`` / ``1e-9``) inputs exercising
  ``FP8_BWD_SCALE_FLOOR``, and CUDA Graph changed-input replay.
- L2-4: Exclusively-owned in-place trailing RoPE backward in ``router_rope.py`` (strict
  aliasing/view/``AddBackward0``/``CatBackward0``/``create_graph``/``FakeTensorMode``/hook
  guards) and fused in-place trailing ``R_inv`` hook ``apply_inv_rope_cos_sin`` on
  ``dsv41_sparse_mqa_autograd`` (0-ULP forward, approximate BF16 ``R_fwd(R_inv(O))`` backward
  reconstruction, exact caller ``out`` and ``out._version`` preservation across downstream
  saved-``out`` consumers with ``retain_graph=True``, and CUDA Graph replay).
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.deepseek_v41 import router_rope, sparse_mqa


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda:0")):
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda:0")


def _diff_bits_bf16(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum().item()
    )


def _diff_bits_f32(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint32) != b.contiguous().view(torch.uint32)).sum().item()
    )


# ---------------------------------------------------------------------------
# Pure-CPU Contract & Autograd Safety Tests
# ---------------------------------------------------------------------------


@pytest.mark.kernel
@pytest.mark.contract
def test_l2_4_can_mutate_grad_inplace_autograd_safety_cpu() -> None:
    """Verify dsv41_can_mutate_grad_inplace admits fresh/ViewBackward0 grads and rejects all aliases."""
    decisions: list[bool] = []
    aliased_base = torch.ones((2, 16), dtype=torch.float32) * 7.0
    aliased_base_ref = aliased_base.clone()

    class _FreshProducer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2.0

        @staticmethod
        def backward(ctx, g):
            return torch.ones_like(g) * 3.0

    class _AliasedViewProducer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2.0

        @staticmethod
        def backward(ctx, g):
            return aliased_base.view(4, 8)

    class _ProbeTarget(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            ok = router_rope.dsv41_can_mutate_grad_inplace(g)
            decisions.append(ok)
            if ok:
                g.mul_(2.0)
                return g
            return g * 2.0

    # 1. Fresh contiguous grad from upstream backward -> ALLOWED (in-place).
    x1 = torch.randn((4, 8), requires_grad=True)
    _FreshProducer.apply(_ProbeTarget.apply(x1)).sum().backward()
    assert decisions[-1] is True
    assert torch.allclose(x1.grad, torch.full_like(x1, 6.0))

    # 2. Fresh ViewBackward0 reshape (exact q / attn_out training pattern) -> ALLOWED (in-place).
    x2 = torch.randn((4, 16), requires_grad=True)
    _FreshProducer.apply(_ProbeTarget.apply(x2).view(4, 2, 8)).sum().backward()
    assert decisions[-1] is True
    assert torch.allclose(x2.grad, torch.full_like(x2, 6.0))

    # 3. Shared AddBackward0 across two branches -> NEVER corrupts sibling!
    x3a = torch.randn((4, 8), requires_grad=True)
    x3b = torch.randn((4, 8), requires_grad=True)
    _FreshProducer.apply(_ProbeTarget.apply(x3a) + _ProbeTarget.apply(x3b)).sum().backward()
    assert decisions[-2] is False  # First branch sees shared refcount == 2 -> safe out-of-place
    assert torch.allclose(x3a.grad, torch.full_like(x3a, 6.0))
    assert torch.allclose(x3b.grad, torch.full_like(x3b, 6.0))

    # 4. CatBackward0 slice -> REJECTED (shared storage with sibling slice).
    x4 = torch.randn((4, 8), requires_grad=True)
    c4 = torch.randn((2, 8), requires_grad=True)
    _FreshProducer.apply(torch.cat((_ProbeTarget.apply(x4), c4), dim=0)).sum().backward()
    assert decisions[-1] is False
    assert torch.allclose(x4.grad, torch.full_like(x4, 6.0))
    assert torch.allclose(c4.grad, torch.full_like(c4, 3.0))

    # 5. User-held grad_output -> REJECTED, user tensor untouched.
    x5 = torch.randn((4, 8), requires_grad=True)
    user_dy = torch.ones((4, 8)) * 5.0
    user_dy_ref = user_dy.clone()
    _ProbeTarget.apply(x5).backward(user_dy)
    assert decisions[-1] is False
    assert torch.equal(user_dy, user_dy_ref)
    assert torch.allclose(x5.grad, torch.full_like(x5, 10.0))

    # 6. Producer returning view of externally held base -> REJECTED, base untouched.
    x6 = torch.randn((4, 8), requires_grad=True)
    _AliasedViewProducer.apply(_ProbeTarget.apply(x6)).sum().backward()
    assert decisions[-1] is False
    assert torch.equal(aliased_base, aliased_base_ref)

    # 7. Higher-order autograd (create_graph=True) -> REJECTED.
    x7 = torch.randn((4, 8), requires_grad=True)
    g7 = torch.autograd.grad(_ProbeTarget.apply(x7).sum(), x7, create_graph=True)[0]
    assert decisions[-1] is False
    assert torch.allclose(g7, torch.full_like(x7, 2.0))

    # 8. Expanded stride-0 non-contiguous grad_output -> REJECTED.
    x8 = torch.randn((4, 8), requires_grad=True)
    _ProbeTarget.apply(x8).backward(torch.ones((1, 8)).expand(4, 8))
    assert decisions[-1] is False
    assert torch.allclose(x8.grad, torch.full_like(x8, 2.0))

    # 9. FakeTensorMode (torch.compile / AOTAutograd tracing) & Tensor subclasses -> REJECTED.
    with FakeTensorMode():
        ft = torch.empty((4, 8), dtype=torch.bfloat16)
        assert router_rope.dsv41_can_mutate_grad_inplace(ft) is False
        assert router_rope.dsv41_can_mutate_grad_inplace(ft.view(2, 16)) is False
    assert router_rope.dsv41_can_mutate_grad_inplace(torch.nn.Parameter(torch.ones(4, 8), requires_grad=False)) is False

    # 10. Tensor.register_hook saving a reference to grad -> REJECTED, saved ref untouched.
    saved_hook_grads: list[torch.Tensor] = []
    x10 = torch.randn((4, 8), requires_grad=True)
    y10 = _ProbeTarget.apply(x10)
    y10.register_hook(lambda g: saved_hook_grads.append(g) and None)
    _FreshProducer.apply(y10).sum().backward()
    assert decisions[-1] is False
    assert len(saved_hook_grads) == 1
    assert torch.allclose(saved_hook_grads[0], torch.full_like(x10, 3.0))
    assert torch.allclose(x10.grad, torch.full_like(x10, 6.0))

    # 11. nn.Module.register_full_backward_hook saving grad_output -> REJECTED, saved ref untouched.
    saved_mod_grads: list[torch.Tensor] = []

    class _ProbeMod(torch.nn.Module):
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return _ProbeTarget.apply(inp)

    mod11 = _ProbeMod()
    mod11.register_full_backward_hook(lambda _m, _gi, go: saved_mod_grads.append(go[0]) and None)
    x11 = torch.randn((4, 8), requires_grad=True)
    _FreshProducer.apply(mod11(x11)).sum().backward()
    assert decisions[-1] is False
    assert len(saved_mod_grads) == 1
    assert torch.allclose(saved_mod_grads[0], torch.full_like(x11, 3.0))
    assert torch.allclose(x11.grad, torch.full_like(x11, 6.0))


@pytest.mark.kernel
@pytest.mark.contract
def test_l2_4_sparse_mqa_version_counter_and_try_finally_contract_cpu() -> None:
    """Anti-regression: verify every o_tail_view mutation preserves out._version and sits under try/finally."""
    src = textwrap.dedent(inspect.getsource(sparse_mqa._Dsv41SparseMqaAutogradFn.backward))
    tree = ast.parse(src)

    def _is_preserve_vc_on_out(with_node: ast.With) -> bool:
        for item in with_node.items:
            call = item.context_expr
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "_unsafe_preserve_version_counter"
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == "out"
            ):
                return True
        return False

    def _is_o_tail_mutation(node: ast.Call) -> str | None:
        # dsv41_interleaved_rope_forward(..., out=o_tail_view)
        if isinstance(node.func, ast.Name) and node.func.id == "dsv41_interleaved_rope_forward":
            for kw in node.keywords:
                if kw.arg == "out" and isinstance(kw.value, ast.Name) and kw.value.id == "o_tail_view":
                    return "rope_overwrite"
        # o_tail_view.copy_(o_tail_backup)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "copy_"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "o_tail_view"
        ):
            return "tail_restore"
        return None

    found: dict[str, tuple[bool, bool]] = {}

    def _walk(node: ast.AST, *, in_preserve_vc: bool, in_try_body: bool, in_finally: bool) -> None:
        if isinstance(node, ast.With):
            next_vc = in_preserve_vc or _is_preserve_vc_on_out(node)
            for stmt in node.body:
                _walk(stmt, in_preserve_vc=next_vc, in_try_body=in_try_body, in_finally=in_finally)
            return
        if isinstance(node, ast.Try):
            for stmt in node.body:
                _walk(stmt, in_preserve_vc=in_preserve_vc, in_try_body=True, in_finally=False)
            for handler in node.handlers:
                for stmt in handler.body:
                    _walk(stmt, in_preserve_vc=in_preserve_vc, in_try_body=in_try_body, in_finally=in_finally)
            for stmt in node.finalbody:
                _walk(stmt, in_preserve_vc=in_preserve_vc, in_try_body=False, in_finally=True)
            return
        if isinstance(node, ast.Call):
            tag = _is_o_tail_mutation(node)
            if tag is not None:
                found[tag] = (in_preserve_vc, in_try_body if tag == "rope_overwrite" else in_finally)
        for child in ast.iter_child_nodes(node):
            _walk(child, in_preserve_vc=in_preserve_vc, in_try_body=in_try_body, in_finally=in_finally)

    _walk(tree, in_preserve_vc=False, in_try_body=False, in_finally=False)
    assert found.get("rope_overwrite") == (True, True), f"Expected rope_overwrite inside preserve_vc+try, got {found}"
    assert found.get("tail_restore") == (True, True), f"Expected tail_restore inside preserve_vc+finally, got {found}"

    # Live CPU autograd reproduction: downstream consumer saves out.reshape(...) (same
    # VersionCounter contract as dsv41_grouped_wo_a_fp8 in modeling.py) under retain_graph=True.
    class _ProducerWithTempTailMut(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            out = x * 2.0
            ctx.save_for_backward(out)
            return out

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
            (out,) = ctx.saved_tensors
            o_tail_view = out.detach()[..., -2:]
            o_tail_backup = o_tail_view.contiguous().clone()
            try:
                with torch.autograd._unsafe_preserve_version_counter(out):
                    o_tail_view.mul_(-1.0)
                return grad_output * 2.0
            finally:
                with torch.autograd._unsafe_preserve_version_counter(out):
                    o_tail_view.copy_(o_tail_backup)

    class _DownstreamSaveOut(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(inp.reshape(-1, 2))
            return inp * 3.0

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
            (saved_view,) = ctx.saved_tensors
            return grad_output * 3.0 + 0.0 * saved_view.reshape(grad_output.shape)

    x = torch.randn((4, 8), requires_grad=True)
    out = _ProducerWithTempTailMut.apply(x)
    out_ref = out.detach().clone()
    v_before = out._version
    loss = _DownstreamSaveOut.apply(out).sum()
    loss.backward(retain_graph=True)
    assert out._version == v_before
    assert torch.equal(out.detach(), out_ref)
    # Second backward would raise RuntimeError ("modified by an inplace operation") if out._version bumped.
    x.grad.zero_()
    loss.backward()
    assert out._version == v_before
    assert torch.equal(out.detach(), out_ref)


@pytest.mark.kernel
@pytest.mark.contract
def test_l2_4_apply_inv_rope_cos_sin_validation_cpu() -> None:
    """Verify Fail-Fast validation on malformed apply_inv_rope_cos_sin inputs."""
    q = torch.zeros((4, 8, 512), dtype=torch.bfloat16)
    kv = torch.zeros((4, 512), dtype=torch.bfloat16)
    sink = torch.zeros((8,), dtype=torch.float32)
    topk = torch.zeros((4, 8), dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int64)

    with pytest.raises(ValueError, match="2-tuple"):
        sparse_mqa.dsv41_sparse_mqa_autograd(
            q, kv, sink, topk, apply_inv_rope_cos_sin=(pos,)  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="2D"):
        sparse_mqa.dsv41_sparse_mqa_autograd(
            q, kv, sink, topk, apply_inv_rope_cos_sin=(pos, torch.zeros((4, 64, 1)))
        )
    with pytest.raises(ValueError, match="rotary_dim"):
        sparse_mqa.dsv41_sparse_mqa_autograd(
            q, kv, sink, topk, apply_inv_rope_cos_sin=(pos, torch.zeros((4, 63)))
        )
    with pytest.raises(ValueError, match="rotary_dim"):
        sparse_mqa.dsv41_sparse_mqa_autograd(
            q, kv, sink, topk, apply_inv_rope_cos_sin=(pos, torch.zeros((4, 514)))
        )


@pytest.mark.kernel
@pytest.mark.contract
def test_l2_2_grouped_woa_backward_wiring_contract_cpu() -> None:
    """Verify grouped wo_a backward CuTe col-quant, DeepGEMM grouped calls, and AOT precompile wiring."""
    bwd_src = inspect.getsource(sparse_mqa._Dsv41GroupedWoAFp8Fn.backward)
    pre_src = inspect.getsource(sparse_mqa.precompile_deepseek_v41_sparse_mqa_cute)

    assert "m_grouped_fp8_gemm_nt_contiguous" in bwd_src
    assert "k_grouped_fp8_gemm_tn_contiguous" in bwd_src
    assert "_get_grouped_woa_fp8_col_quant_cute_kernel" in bwd_src
    assert "amax_floor=FP8_BWD_SCALE_FLOOR" in bwd_src
    assert "fp8_quantize_weight_128x128_transposed" in bwd_src
    assert "sm100_fp8_linear_backward" in bwd_src  # Exact fallback preserved

    assert "woa_fp8_tquant_bwd" in pre_src
    assert "woa_fp8_col_quant" in pre_src
    assert "_get_grouped_woa_fp8_col_quant_cute_kernel" in pre_src


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP & Backward Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_l2_2_grouped_woa_fp8_backward_parity_g1_g8_gpu() -> None:
    """L2-2: Verify grouped wo_a FP8 forward (0-ULP) and backward across G in {1, 8}, T in {16, 129, 513}."""
    dev = _require_sm100()
    from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_backward

    torch.manual_seed(2026)
    k_dim, n_dim = 4096, 1024

    for g_dim in (1, 8):
        for t_dim in (16, 129, 513):
            x_base = torch.randn((t_dim, g_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.25
            w_base = torch.randn((g_dim, n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.05
            dy_base = torch.randn((t_dim, g_dim, n_dim), device=dev, dtype=torch.bfloat16) * 0.25

            # Reference pure-PyTorch FP32 forward & backward.
            dx_fp32_ref = torch.einsum("tgn,gnk->tgk", dy_base.float(), w_base.float())
            dw_fp32_ref = torch.einsum("tgn,tgk->gnk", dy_base.float(), x_base.float())

            # Per-group sm100_fp8_linear_backward reference (force_fp8=True for apples-to-apples FP8).
            dx_per_g = torch.empty((t_dim, g_dim, k_dim), device=dev, dtype=torch.bfloat16)
            dw_per_g = torch.empty((g_dim, n_dim, k_dim), device=dev, dtype=torch.bfloat16)
            for g in range(g_dim):
                gx, gw = sm100_fp8_linear_backward(
                    dy_base[:, g, :].contiguous(),
                    x_base[:, g, :].contiguous(),
                    w_base[g].contiguous(),
                    need_x=True,
                    need_w=True,
                    force_fp8=True,
                )
                assert gx is not None and gw is not None
                dx_per_g[:, g, :].copy_(gx)
                dw_per_g[g].copy_(gw)

            # Test all (need_dx, need_dw) combinations + non-contiguous dy on T=129, G=8.
            combos = (
                ((True, True), (True, False), (False, True))
                if (g_dim == 8 and t_dim == 129)
                else ((True, True),)
            )
            for need_dx, need_dw in combos:
                x_in = x_base.clone().requires_grad_(need_dx)
                w_in = w_base.clone().requires_grad_(need_dw)
                out = sparse_mqa.dsv41_grouped_wo_a_fp8(
                    x_in, w_in, n_groups=g_dim, use_ue8m0=True, fp8_backward=True
                )

                # Forward 0-ULP check vs G=1 group-by-group execution.
                if g_dim == 8 and need_dx and need_dw:
                    for g in range(g_dim):
                        out_g1 = sparse_mqa.dsv41_grouped_wo_a_fp8(
                            x_base[:, g : g + 1, :].contiguous(),
                            w_base[g : g + 1].contiguous(),
                            n_groups=1,
                            use_ue8m0=True,
                            fp8_backward=False,
                        )
                        assert _diff_bits_bf16(out[:, g : g + 1, :], out_g1) == 0

                dy_arg = (
                    dy_base.transpose(0, 1).contiguous().transpose(0, 1)
                    if (g_dim == 8 and t_dim == 129 and need_dx and not need_dw)
                    else dy_base
                )
                out.backward(dy_arg)

                if need_dx:
                    assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
                    cos_dx_ref = torch.nn.functional.cosine_similarity(
                        x_in.grad.float().reshape(-1), dx_fp32_ref.reshape(-1), dim=0
                    ).item()
                    cos_dx_perg = torch.nn.functional.cosine_similarity(
                        x_in.grad.float().reshape(-1), dx_per_g.float().reshape(-1), dim=0
                    ).item()
                    assert cos_dx_ref > 0.995, f"G={g_dim} T={t_dim} dx cos vs FP32 = {cos_dx_ref}"
                    assert cos_dx_perg > 0.999, f"G={g_dim} T={t_dim} dx cos vs per-group = {cos_dx_perg}"
                else:
                    assert x_in.grad is None

                if need_dw:
                    assert w_in.grad is not None and torch.isfinite(w_in.grad).all()
                    cos_dw_ref = torch.nn.functional.cosine_similarity(
                        w_in.grad.float().reshape(-1), dw_fp32_ref.reshape(-1), dim=0
                    ).item()
                    cos_dw_perg = torch.nn.functional.cosine_similarity(
                        w_in.grad.float().reshape(-1), dw_per_g.float().reshape(-1), dim=0
                    ).item()
                    assert cos_dw_ref > 0.995, f"G={g_dim} T={t_dim} dw cos vs FP32 = {cos_dw_ref}"
                    assert cos_dw_perg > 0.999, f"G={g_dim} T={t_dim} dw cos vs per-group = {cos_dw_perg}"
                else:
                    assert w_in.grad is None

    # Small-magnitude (1e-6 and 1e-9) dy anti-regression check exercising FP8_BWD_SCALE_FLOOR=1e-12
    # (would degrade/underflow if forward's 1e-4 amax floor were mistakenly reused in backward).
    t_sm, g_sm = 129, 8
    x_sm_base = torch.randn((t_sm, g_sm, k_dim), device=dev, dtype=torch.bfloat16) * 0.25
    w_sm_base = torch.randn((g_sm, n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.05
    for dy_scale in (1e-6, 1e-9):
        dy_sm = torch.randn((t_sm, g_sm, n_dim), device=dev, dtype=torch.bfloat16) * dy_scale
        dx_sm_ref = torch.einsum("tgn,gnk->tgk", dy_sm.float(), w_sm_base.float())
        dw_sm_ref = torch.einsum("tgn,tgk->gnk", dy_sm.float(), x_sm_base.float())
        x_sm = x_sm_base.clone().requires_grad_(True)
        w_sm = w_sm_base.clone().requires_grad_(True)
        out_sm = sparse_mqa.dsv41_grouped_wo_a_fp8(
            x_sm, w_sm, n_groups=g_sm, use_ue8m0=True, fp8_backward=True
        )
        out_sm.backward(dy_sm)
        assert x_sm.grad is not None and torch.isfinite(x_sm.grad).all()
        assert w_sm.grad is not None and torch.isfinite(w_sm.grad).all()
        assert x_sm.grad.abs().max().item() > 0.0, f"dx underflowed to zero at dy_scale={dy_scale}"
        assert w_sm.grad.abs().max().item() > 0.0, f"dw underflowed to zero at dy_scale={dy_scale}"
        cos_dx_sm = torch.nn.functional.cosine_similarity(
            x_sm.grad.float().reshape(-1), dx_sm_ref.reshape(-1), dim=0
        ).item()
        cos_dw_sm = torch.nn.functional.cosine_similarity(
            w_sm.grad.float().reshape(-1), dw_sm_ref.reshape(-1), dim=0
        ).item()
        assert cos_dx_sm > 0.995, f"small dy_scale={dy_scale} dx cos={cos_dx_sm}"
        assert cos_dw_sm > 0.995, f"small dy_scale={dy_scale} dw cos={cos_dw_sm}"


@pytest.mark.gpu
@pytest.mark.sm100
def test_l2_2_grouped_woa_fp8_cudagraph_replay_gpu() -> None:
    """L2-2: Verify CUDA Graph capture + changed-input replay on grouped wo_a FP8 forward+backward."""
    dev = _require_sm100()
    torch.manual_seed(2027)
    t_dim, g_dim, k_dim, n_dim = 256, 8, 4096, 1024

    x_buf = (torch.randn((t_dim, g_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.2).detach().requires_grad_(True)
    w_buf = (torch.randn((g_dim, n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    dy_buf = torch.randn((t_dim, g_dim, n_dim), device=dev, dtype=torch.bfloat16) * 0.2

    # Warmup on the same non-default stream used for capture (PyTorch 2.14 AccumulateGrad rule).
    capture_stream = torch.cuda.Stream(device=dev)
    capture_stream.wait_stream(torch.cuda.current_stream(device=dev))
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            x_buf.grad = None
            w_buf.grad = None
            y = sparse_mqa.dsv41_grouped_wo_a_fp8(
                x_buf, w_buf, n_groups=g_dim, use_ue8m0=True, fp8_backward=True
            )
            y.backward(dy_buf)
            del y
    torch.cuda.current_stream(device=dev).wait_stream(capture_stream)
    torch.cuda.synchronize()

    x_buf.grad = torch.zeros_like(x_buf)
    w_buf.grad = torch.zeros_like(w_buf)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=capture_stream):
        x_buf.grad.zero_()
        w_buf.grad.zero_()
        y_buf = sparse_mqa.dsv41_grouped_wo_a_fp8(
            x_buf, w_buf, n_groups=g_dim, use_ue8m0=True, fp8_backward=True
        )
        y_buf.backward(dy_buf)

    # Replay with brand-new inputs.
    x_new = torch.randn((t_dim, g_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.3
    w_new = torch.randn((g_dim, n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.04
    dy_new = torch.randn((t_dim, g_dim, n_dim), device=dev, dtype=torch.bfloat16) * 0.3
    with torch.no_grad():
        x_buf.copy_(x_new)
        w_buf.copy_(w_new)
        dy_buf.copy_(dy_new)
    g.replay()
    torch.cuda.synchronize()

    x_e = x_new.clone().requires_grad_(True)
    w_e = w_new.clone().requires_grad_(True)
    y_e = sparse_mqa.dsv41_grouped_wo_a_fp8(
        x_e, w_e, n_groups=g_dim, use_ue8m0=True, fp8_backward=True
    )
    y_e.backward(dy_new)
    assert _diff_bits_bf16(y_buf, y_e) == 0
    assert x_e.grad is not None and w_e.grad is not None
    assert _diff_bits_bf16(x_buf.grad, x_e.grad) == 0
    assert _diff_bits_bf16(w_buf.grad, w_e.grad) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_l2_4_trailing_rope_backward_inplace_and_aliasing_0ulp_gpu() -> None:
    """L2-4A: Verify in-place trailing RoPE backward 0-ULP parity, zero allocation on fresh grads, and alias safety."""
    dev = _require_sm100()
    torch.manual_seed(2028)
    t_dim, heads, dim, rotary_dim = 129, 64, 512, 64
    pos = torch.arange(t_dim, device=dev, dtype=torch.int64)
    cs = router_rope.dsv41_build_rope_cos_sin_cache(
        max_position_embeddings=256, rotary_dim=rotary_dim, rope_theta=10_000.0, device=dev
    )
    x_raw = torch.randn((t_dim, heads, dim), device=dev, dtype=torch.bfloat16)
    dy_raw = torch.randn((t_dim, heads, dim), device=dev, dtype=torch.bfloat16)
    dy_saved = dy_raw.clone()

    for inverse in (False, True):
        # Reference out-of-place backward.
        dx_ref = router_rope._dsv41_trailing_rope_forward(dy_raw, pos, cs, inverse=not inverse)

        # 1. User-held dy: MUST NOT mutate dy_raw, exact 0-ULP dx.
        x1 = x_raw.clone().requires_grad_(True)
        y1 = router_rope.dsv41_apply_trailing_rope(x1, pos, cs, inverse=inverse, inplace=False)
        y1.backward(dy_raw)
        assert torch.equal(dy_raw, dy_saved), "User-held dy was mutated!"
        assert x1.grad is not None and _diff_bits_bf16(x1.grad, dx_ref) == 0

        # 2. Fresh ViewBackward0 grad (modeling q pattern: head_dim=512 + inplace=True + .view):
        #    executes in-place on grad buffer and matches out-of-place 0-ULP!
        captured_ptrs: list[int] = []
        seen_dx_ptrs: list[int] = []

        class _EmitFreshGrad(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp

            @staticmethod
            def backward(ctx, _g):
                fresh = dy_raw.clone()
                captured_ptrs.append(fresh.data_ptr())
                return fresh

        class _ProbeDxPtr(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp.clone()

            @staticmethod
            def backward(ctx, g):
                seen_dx_ptrs.append(g.data_ptr())
                return g

        x2 = x_raw.reshape(t_dim, heads * dim).clone().requires_grad_(True)
        # Non-leaf input enables _Dsv41TrailingRopeInplaceFn; _ProbeDxPtr avoids
        # MulBackward0's downstream allocation so we verify exact in-place ptr reuse.
        y2 = router_rope.dsv41_apply_trailing_rope(
            _ProbeDxPtr.apply(x2), pos, cs, inverse=inverse, inplace=True, head_dim=dim
        )
        z2 = _EmitFreshGrad.apply(y2.view(t_dim, heads, dim))
        z2.sum().backward()
        assert x2.grad is not None and _diff_bits_bf16(x2.grad.view(t_dim, heads, dim), dx_ref) == 0
        # Verify _Dsv41TrailingRopeInplaceFn reused the fresh buffer in-place (zero 2 GiB copy).
        assert seen_dx_ptrs[-1] == captured_ptrs[-1]

        # 3. Shared AddBackward0 sibling (rope(x) + z): MUST NOT corrupt z.grad!
        x3 = x_raw.clone().requires_grad_(True)
        z3 = torch.randn_like(x_raw, requires_grad=True)
        y3 = router_rope.dsv41_apply_trailing_rope(x3, pos, cs, inverse=inverse, inplace=False)
        out3 = _EmitFreshGrad.apply(y3 + z3)
        out3.sum().backward()
        assert x3.grad is not None and z3.grad is not None
        assert _diff_bits_bf16(x3.grad, dx_ref) == 0
        assert _diff_bits_bf16(z3.grad, dy_raw) == 0

        # 4. Non-contiguous dy: exact 0-ULP!
        x4 = x_raw.clone().requires_grad_(True)
        y4 = router_rope.dsv41_apply_trailing_rope(x4, pos, cs, inverse=inverse, inplace=False)
        dy_nc = dy_raw.transpose(0, 1).contiguous().transpose(0, 1)
        y4.backward(dy_nc)
        assert x4.grad is not None and _diff_bits_bf16(x4.grad, dx_ref) == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_l2_4_sparse_mqa_autograd_fused_inv_rope_0ulp_gpu() -> None:
    """L2-4B: Verify dsv41_sparse_mqa_autograd(apply_inv_rope_cos_sin=...) 0-ULP fwd, bwd, retain_graph, & CUDA Graph."""
    dev = _require_sm100()
    torch.manual_seed(2029)
    t_dim, heads, dim, rotary_dim = 129, 64, 512, 64

    pos = torch.arange(t_dim, device=dev, dtype=torch.int64)
    cs = router_rope.dsv41_build_rope_cos_sin_cache(
        max_position_embeddings=256, rotary_dim=rotary_dim, rope_theta=10_000.0, device=dev
    )
    q0 = torch.randn((t_dim, heads, dim), device=dev, dtype=torch.bfloat16) * 0.25
    kv0 = torch.randn((t_dim, dim), device=dev, dtype=torch.bfloat16) * 0.25
    sink0 = torch.randn((heads,), device=dev, dtype=torch.float32) * 0.1
    topk = sparse_mqa.dsv41_build_window_topk_idxs(pos, window_size=128)
    dout0 = torch.randn((t_dim, heads, dim), device=dev, dtype=torch.bfloat16) * 0.25
    dout_saved = dout0.clone()

    # Unfused reference: dsv41_apply_trailing_rope(dsv41_sparse_mqa_autograd(...), inverse=True)
    qr = q0.clone().requires_grad_(True)
    kvr = kv0.clone().requires_grad_(True)
    sr = sink0.clone().requires_grad_(True)
    out_raw = sparse_mqa.dsv41_sparse_mqa_autograd(qr, kvr, sr, topk)
    out_ref = router_rope.dsv41_apply_trailing_rope(out_raw, pos, cs, inverse=True)
    out_ref.backward(dout0)

    # Fused L2-4B: apply_inv_rope_cos_sin=(pos, cs) with a downstream autograd consumer
    # saving a reshaped view of `out_fused` (matching dsv41_grouped_wo_a_fp8 in modeling.py)
    # under retain_graph=True so any bump to `out_fused._version` triggers RuntimeError.
    class _SaveOutConsumer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(inp.reshape(t_dim, 8, -1))
            return inp.clone()

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
            (saved_view,) = ctx.saved_tensors
            return grad_out + 0.0 * saved_view.reshape(grad_out.shape)

    qf = q0.clone().requires_grad_(True)
    kvf = kv0.clone().requires_grad_(True)
    sf = sink0.clone().requires_grad_(True)
    out_fused = sparse_mqa.dsv41_sparse_mqa_autograd(
        qf, kvf, sf, topk, apply_inv_rope_cos_sin=(pos, cs)
    )
    # 1. Exact 0-ULP forward parity vs unfused!
    assert _diff_bits_bf16(out_fused, out_ref) == 0
    out_before_bwd = out_fused.detach().clone()
    version_before_bwd = out_fused._version
    out_downstream = _SaveOutConsumer.apply(out_fused)

    # 2. First backward (retain_graph=True): caller-retained out_fused, out_fused._version,
    #    and dout0 MUST remain bit-exact!
    out_downstream.backward(dout0, retain_graph=True)
    assert out_fused._version == version_before_bwd, (
        f"out_fused._version bumped {version_before_bwd} -> {out_fused._version}"
    )
    assert torch.equal(out_fused.detach(), out_before_bwd), "Caller-retained out_fused was mutated!"
    assert torch.equal(dout0, dout_saved), "User-held dout0 was mutated!"

    assert qf.grad is not None and kvf.grad is not None and sf.grad is not None
    assert qr.grad is not None and kvr.grad is not None and sr.grad is not None
    for name, a, b in (
        ("dq", qf.grad.float(), qr.grad.float()),
        ("dkv", kvf.grad.float(), kvr.grad.float()),
        ("dsink", sf.grad.float(), sr.grad.float()),
    ):
        assert torch.isfinite(a).all(), f"non-finite {name}"
        cos = torch.nn.functional.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item()
        assert cos > 0.9999, f"fused inv-rope {name} cosine vs unfused = {cos}"

    # 3. Second backward through the downstream saved-`out` consumer verifies version counter
    #    stayed intact (would raise RuntimeError on version mismatch) and grads repeat 0-ULP!
    dq1 = qf.grad.clone()
    qf.grad.zero_()
    kvf.grad.zero_()
    sf.grad.zero_()
    out_downstream.backward(dout0)
    assert out_fused._version == version_before_bwd
    assert _diff_bits_bf16(qf.grad, dq1) == 0
    assert torch.equal(out_fused.detach(), out_before_bwd)

    # 4. dsink-only fast path with apply_inv_rope_cos_sin.
    s_only = sink0.clone().requires_grad_(True)
    out_s = sparse_mqa.dsv41_sparse_mqa_autograd(
        q0.detach(), kv0.detach(), s_only, topk, apply_inv_rope_cos_sin=(pos, cs)
    )
    out_s.backward(dout0)
    assert s_only.grad is not None and torch.isfinite(s_only.grad).all()
    cos_s = torch.nn.functional.cosine_similarity(
        s_only.grad.float(), sr.grad.float(), dim=0
    ).item()
    assert cos_s > 0.9999

    # 5. CUDA Graph capture + changed-input replay on fused forward (0-ULP vs eager).
    q_cg = q0.clone()
    kv_cg = kv0.clone()
    s_cg = sink0.clone()
    with torch.no_grad():
        _ = sparse_mqa.dsv41_sparse_mqa_autograd(
            q_cg, kv_cg, s_cg, topk, apply_inv_rope_cos_sin=(pos, cs)
        )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        out_cg = sparse_mqa.dsv41_sparse_mqa_autograd(
            q_cg, kv_cg, s_cg, topk, apply_inv_rope_cos_sin=(pos, cs)
        )
    q_new = torch.randn_like(q0) * 0.3
    kv_new = torch.randn_like(kv0) * 0.3
    q_cg.copy_(q_new)
    kv_cg.copy_(kv_new)
    g.replay()
    torch.cuda.synchronize()
    with torch.no_grad():
        out_eager = sparse_mqa.dsv41_sparse_mqa_autograd(
            q_new, kv_new, s_cg, topk, apply_inv_rope_cos_sin=(pos, cs)
        )
    assert _diff_bits_bf16(out_cg, out_eager) == 0
